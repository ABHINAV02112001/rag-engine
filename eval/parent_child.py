"""Row 4 pilot: parent/child chunks, with the parent being the PDF page.

``uv run python -m eval.parent_child`` is a FREE dry run: it reads the saved pypdf text of the 15
bake-off documents, cuts it into children, and prints counts, tokens, context sizes and the
expected cost. Nothing is embedded, stored or paid for. The paid pilot is not built yet: it waits
for approval.

The change under test is described, with its decision rule, in "Row 4" of eval/ablation.md. The
design and the rule are fixed before any paid run. Search small pieces of each page (children)
but give the model the whole page (the parent) of the best pieces. This module holds the exact
definitions the pilot is judged by:

  * ``select_parents``: how the best 5 distinct pages are chosen from the children found;
  * ``score_question``: how recall@5 and MRR are counted on pages;
  * ``context_tokens``: how many tokens would be handed to the model;
  * ``pilot_verdict``: the decision rule.

Only counts are printed: never page text or questions.
"""

import argparse
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.bakeoff import BAKEOFF_DOCUMENTS, DEFAULT_MAX_COST_USD, size_summary
from eval.datasets import EvalQuestion, load_datasets
from eval.metrics import recall_at_k, reciprocal_rank
from src.common.types import RetrievedChunk
from src.ingestion.cache import CachedParser, ParseCache
from src.ingestion.chunking import (
    CHILD_MIN_LAST_TOKENS,
    CHILD_TOKENS,
    TiktokenEncoder,
    chunk_children,
    chunk_pages,
)
from src.ingestion.corpus import load_corpus
from src.ingestion.embedder import EMBEDDING_PRICE_PER_MILLION, cost_usd
from src.ingestion.parsers import read_document
from src.ingestion.pdf_text import PypdfParser
from src.retrieval.vector import SearchHit

# --- the design, fixed before any paid run ------------------------------------------------------

CHILDREN_SEARCHED = 25  # the closest children taken from the search
PARENTS_USED = 5  # distinct pages handed to the model (and counted by recall@5 and MRR)
PARENT_CAP_TOKENS = 1_500  # the most tokens of one page handed to the model
PILOT_LABEL = "pypdf-children"  # the workspaces of the pilot would be bakeoff-pypdf-children-*

# --- the decision rule, fixed before any paid run -------------------------------------------------

# Proceed to the full 197-question run only if recall@5 over all 81 questions is at least this
# (5 points above pypdf with fixed chunks, 0.815) AND the golden set's recall@5 is at least the
# second figure (at most one lost page: 38 of 39 questions is 0.974).
PILOT_MIN_RECALL = 0.865
PILOT_MIN_GOLDEN_RECALL = 0.974


@dataclass(frozen=True)
class Parent:
    """One page chosen to be read, and where it came from."""

    document: str
    page: int
    rank: int  # 1 is the page of the closest child
    child_rank: int  # the rank, among all children searched, of this page's best child


def select_parents(hits: Sequence[SearchHit], n: int = PARENTS_USED) -> list[Parent]:
    """The best ``n`` distinct pages, from the children found by the search.

    Children are walked from the closest. The first time a (document, page) is seen it becomes
    the next parent, and any later child of the same page is dropped. The walk stops at ``n``
    parents. If the children found cover fewer than ``n`` pages, fewer parents are returned:
    the list is never padded. A parent's rank is its position in this list, so it is the rank of
    its best child among the distinct pages.
    """
    parents: list[Parent] = []
    seen: set[tuple[str, int]] = set()
    for hit in sorted(hits, key=lambda h: h.rank):
        key = (hit.document, hit.pages[0])  # a child has exactly one page
        if key in seen:
            continue
        seen.add(key)
        parents.append(Parent(hit.document, hit.pages[0], len(parents) + 1, hit.rank))
        if len(parents) == n:
            break
    return parents


def parents_as_retrieved(parents: Sequence[Parent]) -> list[RetrievedChunk]:
    """Each parent as one retrieved item with one page, so the harness's own metrics count it."""
    return [RetrievedChunk(document=p.document, pages=[p.page], rank=p.rank) for p in parents]


def score_question(question: EvalQuestion, parents: Sequence[Parent], table: bool) -> dict:
    """recall@5 and the reciprocal rank of one question, counted on pages.

    recall@5 is the share of the question's gold pages that are among the parents' pages, from
    the right document only. The reciprocal rank is 1 divided by the rank (1 to 5) of the first
    parent whose page is a gold page, or 0 if none is. These are the harness's own functions
    (``eval/metrics.py``), so the counting is the same as in every other row. The dict has the
    same keys as the bake-off's rows, so ``summarize_rows`` can group them.
    """
    retrieved = parents_as_retrieved(parents)
    return {
        "id": question.id,
        "dataset": question.dataset,
        "document": question.document,
        "type": question.type,
        "table": table,
        "recall": recall_at_k(question.document, question.pages, retrieved, PARENTS_USED),
        "rr": reciprocal_rank(question.document, question.pages, retrieved, PARENTS_USED),
    }


def context_tokens(
    parents: Sequence[Parent],
    page_tokens: Mapping[tuple[str, int], int],
    cap: int = PARENT_CAP_TOKENS,
) -> int:
    """Tokens handed to the model: each parent's page, at most ``cap`` tokens of it."""
    return sum(min(page_tokens.get((p.document, p.page), 0), cap) for p in parents)


def pilot_verdict(summary: dict) -> dict:
    """Apply the decision rule to ``summarize_rows`` output."""
    recall_all = summary["all"]["recall"]
    recall_golden = summary["golden"]["recall"]
    big_enough = recall_all + 1e-9 >= PILOT_MIN_RECALL
    golden_kept = recall_golden + 1e-9 >= PILOT_MIN_GOLDEN_RECALL
    return {
        "proceed": big_enough and golden_kept,
        "recall_all": recall_all,
        "recall_golden": recall_golden,
        "big_enough": big_enough,
        "golden_kept": golden_kept,
    }


def format_pilot_verdict(verdict: dict) -> str:
    return (
        f"recall@5 over all questions {verdict['recall_all']:.3f} "
        f"(needs at least {PILOT_MIN_RECALL}): {'yes' if verdict['big_enough'] else 'no'}; "
        f"golden recall@5 {verdict['recall_golden']:.3f} "
        f"(needs at least {PILOT_MIN_GOLDEN_RECALL}): {'yes' if verdict['golden_kept'] else 'no'}. "
        + (
            "VERDICT: proceed to the full 197-question run (it needs your approval)."
            if verdict["proceed"]
            else 'VERDICT: "no gain, dropped": pypdf with fixed chunks is kept.'
        )
    )


# --- the free dry run ------------------------------------------------------------------------


def _summary(values: Sequence[int]) -> dict:
    ordered = sorted(values)
    return {
        "pages": len(ordered),
        "mean": statistics.fmean(ordered) if ordered else 0.0,
        "median": statistics.median(ordered) if ordered else 0,
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))] if ordered else 0,
        "largest": ordered[-1] if ordered else 0,
        "over_cap": sum(v > PARENT_CAP_TOKENS for v in ordered),
    }


def run_plan(cache_dir: Path | None) -> int:
    corpus = {d.document: d for d in load_corpus()}
    docs = [corpus[name] for name in BAKEOFF_DOCUMENTS]
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    parser = CachedParser(PypdfParser(), cache)
    encoder = TiktokenEncoder()

    print("ROW 4 PILOT, DRY RUN: nothing is embedded, stored or paid for\n")
    print(
        f"{'document':<42}{'pages':>6}{'children':>9}{'child tokens':>14}{'fixed chunks':>14}"
        f"{'fixed tokens':>14}{'pages>1500':>11}"
    )
    child_tokens: list[int] = []
    page_tokens: list[int] = []
    totals = {"children": 0, "tokens": 0, "fixed_chunks": 0, "fixed_tokens": 0, "pages": 0}
    for doc in docs:
        pages = read_document(parser, doc.path).pages
        pairs = [(p.page, p.text) for p in pages]
        children = chunk_children(pairs, encoder)
        fixed = chunk_pages(pairs, encoder)
        sizes = [len(encoder.encode(p.text)) for p in pages if p.text.strip()]
        over = sum(s > PARENT_CAP_TOKENS for s in sizes)
        child_tokens.extend(c.token_count for c in children)
        page_tokens.extend(sizes)
        tokens = sum(c.token_count for c in children)
        fixed_tokens = sum(c.token_count for c in fixed)
        print(
            f"{doc.document:<42}{len(sizes):>6}{len(children):>9}{tokens:>14,}{len(fixed):>14}"
            f"{fixed_tokens:>14,}{over:>11}"
        )
        totals["children"] += len(children)
        totals["tokens"] += tokens
        totals["fixed_chunks"] += len(fixed)
        totals["fixed_tokens"] += fixed_tokens
        totals["pages"] += len(sizes)
    print(
        f"{'TOTAL':<42}{totals['pages']:>6}{totals['children']:>9}{totals['tokens']:>14,}"
        f"{totals['fixed_chunks']:>14}{totals['fixed_tokens']:>14,}"
        f"{sum(s > PARENT_CAP_TOKENS for s in page_tokens):>11}"
    )

    child = size_summary(child_tokens)
    page = _summary(page_tokens)
    print(
        f"\nchildren: {child['chunks']:,}, median {child['median']:.0f} tokens, 90th percentile "
        f"{child['p90']}, largest {child['largest']}, {child['small']} under 100 tokens"
    )
    print(
        f"pages (the parents): {page['pages']:,} with text, mean {page['mean']:.0f} tokens, "
        f"median {page['median']:.0f}, 90th percentile {page['p90']}, largest {page['largest']}; "
        f"{page['over_cap']} pages are over the {PARENT_CAP_TOKENS:,}-token cap"
    )
    capped_mean = statistics.fmean(min(s, PARENT_CAP_TOKENS) for s in page_tokens)
    fixed_mean = totals["fixed_tokens"] / totals["fixed_chunks"]
    print(
        f"\ncontext handed to the model per question: {PARENTS_USED} pages, so about "
        f"{PARENTS_USED * capped_mean:,.0f} tokens for average pages (never more than "
        f"{PARENTS_USED * PARENT_CAP_TOKENS:,}); today's {PARENTS_USED} fixed chunks are about "
        f"{PARENTS_USED * fixed_mean:,.0f} (never more than {PARENTS_USED * 800:,})"
    )

    question_tokens = sum(
        len(encoder.encode(q.question))
        for q in load_datasets(["golden", "financebench"])
        if q.document in BAKEOFF_DOCUMENTS and not q.is_unanswerable
    )
    cost = cost_usd(totals["tokens"] + question_tokens)
    print(
        f"\nthe paid pilot would embed {totals['tokens']:,} tokens of children and "
        f"{question_tokens:,} of questions: about ${cost:.4f} "
        f"(${EMBEDDING_PRICE_PER_MILLION} per million tokens; cap ${DEFAULT_MAX_COST_USD:.2f}). "
        "It needs no database change."
    )
    print(
        f"\ndesign: children of {CHILD_TOKENS} tokens (a last piece under {CHILD_MIN_LAST_TOKENS} "
        f"is joined to the one before), none crossing a page, no overlap; the {CHILDREN_SEARCHED} "
        f"closest children are searched; the best {PARENTS_USED} distinct pages are read, each "
        f"capped at {PARENT_CAP_TOKENS:,} tokens"
    )
    print(
        f"decision rule: proceed to the full 197-question run only if recall@5 over all 81 "
        f"questions is at least {PILOT_MIN_RECALL} and golden recall@5 is at least "
        f"{PILOT_MIN_GOLDEN_RECALL}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Row 4 pilot (parent/child): the free dry run.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    args = parser.parse_args(argv)
    return run_plan(args.cache_dir)


if __name__ == "__main__":
    sys.exit(main())
