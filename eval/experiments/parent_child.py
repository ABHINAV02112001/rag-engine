"""Row 4 pilot: parent/child chunks, with the parent being the PDF page.

``uv run python -m eval.experiments.parent_child`` is a FREE dry run: it reads the
saved pypdf text of the 15 bake-off documents, cuts it into children, and prints counts, tokens,
context sizes and the expected cost. Nothing is embedded, stored or paid for. ``--yes`` runs the
paid pilot, once: it embeds the children, scores the 81 questions, and applies the decision rule.

The change under test is described, with its decision rule, in "Row 4" of
eval/notes/baseline-and-parsing.md. The design and the rule are fixed before any paid run. Search
small pieces of each page (children) but give the model the whole page (the parent) of the best
pieces. This module holds the exact definitions the pilot is judged by:

  * ``select_parents``: how the best 5 distinct pages are chosen from the children found;
  * ``score_question``: how recall@5 and MRR are counted on pages;
  * ``context_tokens``: how many tokens would be handed to the model;
  * ``pilot_verdict``: the decision rule.

Only counts are printed: never page text or questions.
"""

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from eval.bakeoff import (
    BAKEOFF_DOCUMENTS,
    DEFAULT_MAX_COST_USD,
    RESULTS_DIR,
    compare_rows,
    git_state,
    size_summary,
    summarize_rows,
    table_question_ids,
    workspace_name,
)
from eval.datasets import EvalQuestion, load_datasets
from eval.metrics import recall_at_k, reciprocal_rank
from src.common.config import get_settings
from src.common.db import make_engine, make_session_factory
from src.common.types import RetrievedChunk
from src.ingestion.cache import CachedParser, ParseCache
from src.ingestion.chunking import (
    CHILD_MIN_LAST_TOKENS,
    CHILD_TOKENS,
    EMBEDDING_MODEL,
    TiktokenEncoder,
    chunk_children,
    chunk_pages,
)
from src.ingestion.corpus import CorpusDocument, load_corpus
from src.ingestion.embedder import EMBEDDING_PRICE_PER_MILLION, OpenAIEmbedder, cost_usd
from src.ingestion.ingest import ingest
from src.ingestion.parsers import read_document
from src.ingestion.pdf_text import PypdfParser
from src.retrieval.vector import SearchHit, as_retrieved, search

# --- the design, fixed before any paid run ------------------------------------------------------

CHILDREN_SEARCHED = 25  # the closest children taken from the search
PARENTS_USED = 5  # distinct pages handed to the model (and counted by recall@5 and MRR)
PARENT_CAP_TOKENS = 1_500  # the most tokens of one page handed to the model
PILOT_LABEL = "pypdf-children"  # the pilot's workspaces are bakeoff-pypdf-children-*
PILOT_FILE = RESULTS_DIR / "parent_child.json"  # ignored by git; its existence means "already run"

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


# --- the paid pilot, run once ----------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile by the nearest-rank method (the smallest value that at least q of
    the values do not exceed)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else 0.0


def context_stats(values: Sequence[int]) -> dict:
    """Mean, 95th percentile and largest number of tokens handed to the model per question."""
    return {
        "questions": len(values),
        "mean": statistics.fmean(values) if values else 0.0,
        "p95": percentile(values, 0.95),
        "largest": max(values) if values else 0,
    }


def differences(parent_rows: Sequence[dict], fixed_rows: Sequence[dict]) -> list[dict]:
    """The questions on which the two arms found different shares of the gold pages."""
    fixed = {r["id"]: r for r in fixed_rows}
    out = []
    for row in parent_rows:
        other = fixed[row["id"]]
        if row["recall"] != other["recall"]:
            out.append(
                {
                    "id": row["id"],
                    "document": row["document"],
                    "dataset": row["dataset"],
                    "table": row["table"],
                    "fixed_recall": other["recall"],
                    "parent_child_recall": row["recall"],
                    "winner": "parent/child" if row["recall"] > other["recall"] else "fixed",
                }
            )
    return out


def run_pilot(max_cost_usd: float, cache_dir: Path | None, rerun: bool) -> int:
    """Embed the children, score the questions, apply the decision rule. Run once."""
    key = get_settings().openai_api_key
    if key is None:
        print("OPENAI_API_KEY is not set in .env")
        return 2
    if PILOT_FILE.exists() and not rerun:
        print(
            "The row 4 pilot has already been run (its results are saved). It is run once: "
            "use --rerun only to repeat it on purpose."
        )
        return 2
    corpus = {d.document: d for d in load_corpus()}
    docs = [corpus[name] for name in BAKEOFF_DOCUMENTS]
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    parser = CachedParser(PypdfParser(), cache)
    encoder = TiktokenEncoder()
    questions = [
        q for q in load_datasets(["golden", "financebench"]) if q.document in BAKEOFF_DOCUMENTS
    ]
    answerable = [q for q in questions if not q.is_unanswerable]
    table_ids = table_question_ids(answerable)
    embedder = OpenAIEmbedder(key)
    factory = make_session_factory(make_engine())
    say = lambda message: print(message, flush=True)  # noqa: E731

    say("=== embed and store the children")
    mine = [
        CorpusDocument(
            workspace_name(PILOT_LABEL, d.workspace.removeprefix("eval-")), d.document, d.path
        )
        for d in docs
    ]
    result = ingest(
        mine,
        session_factory=factory,
        embedder=embedder,
        dry_run=False,
        workers=1,
        parser=parser,
        chunker=chunk_children,
        max_cost_usd=max_cost_usd,
        progress=say,
    )
    spent_tokens = sum(w.billed_tokens for w in result.workspaces.values())
    failed = [f"{d}: {reason}" for w in result.workspaces.values() for d, reason in w.failed]
    if result.stopped_because or failed:
        say(f"STOPPED: {result.stopped_because or '; '.join(failed)}")
        return 1
    question_tokens = sum(len(encoder.encode(q.question)) for q in answerable)
    if cost_usd(spent_tokens + question_tokens) > max_cost_usd:
        say("STOPPED: embedding the questions would pass the cost cap")
        return 1
    embedded = embedder.embed_batch([q.question for q in answerable])
    spent_tokens += embedded.billed_tokens

    say("=== scoring (both arms use the same question vectors)")
    page_tokens: dict[tuple[str, int], int] = {}
    for doc in docs:
        for page in read_document(parser, doc.path).pages:
            page_tokens[(doc.document, page.page)] = len(encoder.encode(page.text))

    child_rows, fixed_rows = [], []
    for q, vector in zip(answerable, embedded.vectors, strict=True):
        is_table = q.id in table_ids
        with factory() as session:
            children = search(
                session,
                workspace_id=workspace_name(PILOT_LABEL, q.dataset),
                query_embedding=vector,
                embedding_model=EMBEDDING_MODEL,
                k=CHILDREN_SEARCHED,
            )
            fixed = search(
                session,
                workspace_id=workspace_name("pypdf", q.dataset),
                query_embedding=vector,
                embedding_model=EMBEDDING_MODEL,
                k=PARENTS_USED,
            )
        parents = select_parents(children)
        row = score_question(q, parents, is_table)
        row["context_tokens"] = context_tokens(parents, page_tokens)
        row["pages_found"] = len(parents)
        child_rows.append(row)
        retrieved = as_retrieved(fixed)
        fixed_rows.append(
            {
                "id": q.id,
                "dataset": q.dataset,
                "document": q.document,
                "type": q.type,
                "table": is_table,
                "recall": recall_at_k(q.document, q.pages, retrieved, PARENTS_USED),
                "rr": reciprocal_rank(q.document, q.pages, retrieved, PARENTS_USED),
                "context_tokens": sum(len(encoder.encode(h.text)) for h in fixed),
            }
        )

    arms = {
        "pypdf, fixed chunks": {
            "retrieval": summarize_rows(fixed_rows),
            "context": context_stats([r["context_tokens"] for r in fixed_rows]),
            "rows": fixed_rows,
        },
        "parent/child (parent = page)": {
            "retrieval": summarize_rows(child_rows),
            "context": context_stats([r["context_tokens"] for r in child_rows]),
            "rows": child_rows,
        },
    }
    verdict = pilot_verdict(arms["parent/child (parent = page)"]["retrieval"])
    out = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": git_state(),
        "questions": {
            "answerable": len(answerable),
            "table": len(table_ids & {q.id for q in answerable}),
        },
        "arms": arms,
        "verdict": verdict,
        "paired": compare_rows(child_rows, fixed_rows),
        "differences": differences(child_rows, fixed_rows),
        "children": {
            "chunks": sum(w.chunks for w in result.workspaces.values()),
            "tokens": sum(w.estimated_tokens for w in result.workspaces.values()),
            "mean_pages_found": statistics.fmean(r["pages_found"] for r in child_rows),
            "fewer_than_5_pages": sum(r["pages_found"] < PARENTS_USED for r in child_rows),
        },
        "spent_usd": cost_usd(spent_tokens),
        "max_cost_usd": max_cost_usd,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")

    groups = ("all", "golden", "financebench", "table", "text")
    for metric, label in (("recall", "recall@5"), ("mrr", "MRR")):
        say(f"\n{label} | " + " | ".join(groups))
        for name, arm in arms.items():
            say(f"{name} | " + " | ".join(f"{arm['retrieval'][g][metric]:.3f}" for g in groups))
    for name, arm in arms.items():
        c = arm["context"]
        say(
            f"tokens handed to the model, {name}: mean {c['mean']:,.0f}, 95th percentile "
            f"{c['p95']:,.0f}, largest {c['largest']:,}"
        )
    say(f"question by question: {out['paired']}")
    say(format_pilot_verdict(verdict))
    say(f"spent ${out['spent_usd']:.4f} (cap ${max_cost_usd:.2f}); saved to {PILOT_FILE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Row 4 pilot (parent/child). Without --yes: the free dry run."
    )
    parser.add_argument("--yes", action="store_true", help="run the paid pilot (costs money)")
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--rerun", action="store_true", help="repeat a pilot that was already run")
    parser.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    args = parser.parse_args(argv)
    if args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")
    if not args.yes:
        return run_plan(args.cache_dir)
    return run_pilot(args.max_cost_usd, args.cache_dir, args.rerun)


if __name__ == "__main__":
    sys.exit(main())
