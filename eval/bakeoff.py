"""Parser bake-off tools: ``uv run --group bakeoff python -m eval.bakeoff pages ...``.

Step 3 part: the page-number check. Every question in the answer keys says on which PDF page its
evidence sits (1-based). A parser whose page numbers are off by one, or that drops a page, would
make every later retrieval score wrong in a way that looks like bad retrieval. This check parses
a document, finds for each piece of evidence the page whose text matches it best, and compares
that page with the answer key's page.

The evidence texts come from the FinanceBench source file (the full text of each evidence page,
under data/) and from the quotes in the golden set. The match ignores layout and word order, so
a table written differently by two parsers still matches:

  * a page is a set of lowercase words and numbers;
  * a word that appears on few pages of the document counts for more than one that appears on
    many (weight 1 / number of pages that contain it), so "the" decides nothing;
  * a page's score is the weight of the evidence words found on it, as a share of the weight of
    ALL the evidence words (1.0: everything is on this page). A word that is nowhere in the
    parsed document counts with the highest weight, as if it were on one page only, so text the
    parser lost lowers every page's score instead of being ignored.

Only counts are printed: never page text, evidence text or questions.
"""

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.common.interfaces import Parser
from src.common.types import PageText
from src.ingestion.cache import CachedParser, ParseCache
from src.ingestion.corpus import CORPORA, REPO_ROOT, CorpusDocument, load_corpus
from src.ingestion.parsers import DoclingParser, PyMuPDF4LLMParser, ScannedPdfError, read_document
from src.ingestion.pdf_text import ExtractionError, PypdfParser

FINANCEBENCH_SOURCE = REPO_ROOT / "data" / "financebench" / "financebench_open_source.jsonl"
GOLDEN_FILE = CORPORA["eval-golden"]
FINANCEBENCH_FILE = CORPORA["eval-financebench"]

# An evidence text counts as found on a page when at least this share of its weight is there.
MIN_MATCH_SCORE = 0.5

PARSERS: dict[str, type] = {
    "pypdf": PypdfParser,
    "docling": DoclingParser,
    "pymupdf4llm": PyMuPDF4LLMParser,
}

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


# --- evidence from the answer keys ------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    workspace: str
    document: str
    page: int  # 1-based PDF page from the answer key
    reference: str  # text that is on that page (used for matching only, never printed)


def answer_key_pages(workspaces: Sequence[str] | None = None) -> dict[tuple[str, str], set[int]]:
    """For each (workspace, document): every page that some question names as evidence."""
    pages: dict[tuple[str, str], set[int]] = {}
    for workspace in workspaces or CORPORA:
        raw = json.loads(CORPORA[workspace].read_text(encoding="utf-8"))
        for question in raw["questions"]:
            if question["pages"]:
                pages.setdefault((workspace, question["document"]), set()).update(question["pages"])
    return pages


def load_evidence(workspaces: Sequence[str] | None = None) -> list[Evidence]:
    """All evidence items that carry text: golden-set quotes and FinanceBench evidence pages."""
    chosen = list(workspaces or CORPORA)
    items: list[Evidence] = []
    if "eval-golden" in chosen:
        raw = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
        for question in raw["questions"]:
            for item in question.get("evidence", []):
                items.append(
                    Evidence("eval-golden", question["document"], item["page"], item["quote"])
                )
    if "eval-financebench" in chosen and FINANCEBENCH_SOURCE.exists():
        with FINANCEBENCH_SOURCE.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for item in row["evidence"]:
                    items.append(
                        Evidence(
                            "eval-financebench",
                            item["doc_name"],
                            item["evidence_page_num"] + 1,  # FinanceBench counts from 0
                            item["evidence_text_full_page"],
                        )
                    )
    return items


# --- finding the page ------------------------------------------------------------------------


class PageIndex:
    """The words of every page of one document, ready to match evidence against."""

    def __init__(self, pages: Sequence[PageText]) -> None:
        self.page_words = {p.page: words(p.text) for p in pages}
        frequency: Counter[str] = Counter()
        for page_words in self.page_words.values():
            frequency.update(page_words)
        self.weight = {word: 1 / count for word, count in frequency.items()}

    def scores(self, reference: str) -> dict[int, float]:
        """Per page: share of the evidence's weight found on it. Empty if it has no words."""
        reference_words = words(reference)
        total = sum(self.weight.get(w, 1.0) for w in reference_words)
        if total == 0:
            return {}
        return {
            page: sum(self.weight[w] for w in reference_words if w in page_words) / total
            for page, page_words in self.page_words.items()
        }


@dataclass(frozen=True)
class PageCheck:
    gold_page: int
    best_page: int | None
    gold_score: float
    best_score: float
    status: str  # match | shifted | elsewhere | not found


def check_page(index: PageIndex, gold_page: int, reference: str) -> PageCheck:
    scores = index.scores(reference)
    if not scores:
        return PageCheck(gold_page, None, 0.0, 0.0, "not found")
    best_score = max(scores.values())
    gold_score = scores.get(gold_page, 0.0)
    best_page = gold_page if gold_score >= best_score - 1e-9 else max(scores, key=scores.get)  # type: ignore[arg-type]
    if best_score < MIN_MATCH_SCORE:
        status = "not found"
    elif best_page == gold_page:
        status = "match"
    elif abs(best_page - gold_page) == 1:
        status = "shifted"  # the text is on the neighbouring page: a numbering problem
    else:
        status = "elsewhere"
    return PageCheck(gold_page, best_page, gold_score, best_score, status)


@dataclass(frozen=True)
class DocumentCheck:
    workspace: str
    document: str
    parsed_pages: int
    pdf_pages: int
    evidence: int
    in_answer_key: int  # evidence items whose page is also named by a question in our files
    statuses: Counter

    @property
    def page_count_ok(self) -> bool:
        return self.parsed_pages == self.pdf_pages


def check_document(
    doc: CorpusDocument,
    pages: Sequence[PageText],
    pdf_pages: int,
    evidence: Sequence[Evidence],
    key_pages: set[int],
) -> DocumentCheck:
    index = PageIndex(pages)
    mine = [e for e in evidence if (e.workspace, e.document) == (doc.workspace, doc.document)]
    statuses: Counter = Counter(check_page(index, e.page, e.reference).status for e in mine)
    return DocumentCheck(
        workspace=doc.workspace,
        document=doc.document,
        parsed_pages=len(pages),
        pdf_pages=pdf_pages,
        evidence=len(mine),
        in_answer_key=sum(e.page in key_pages for e in mine),
        statuses=statuses,
    )


# --- the command -----------------------------------------------------------------------------


def pdf_page_count(path: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(path)).pages)


def make_parser(name: str, cache_dir: Path | None) -> CachedParser:
    parser: Parser = PARSERS[name]()
    return CachedParser(parser, ParseCache(cache_dir) if cache_dir else None)


def run_pages(parser_name: str, documents: Sequence[str], cache_dir: Path | None) -> int:
    corpus = {d.document: d for d in load_corpus()}
    unknown = [d for d in documents if d not in corpus]
    if unknown:
        print(f"unknown document: {unknown[0]}")
        return 2
    evidence = load_evidence()
    key_pages = answer_key_pages()
    parser = make_parser(parser_name, cache_dir)
    print(f"parser: {parser.name}")
    print(
        f"{'document':<34}{'pages':>9}{'evidence':>10}{'in key':>8}{'match':>7}"
        f"{'shifted':>9}{'elsewhere':>11}{'not found':>11}{'seconds':>9}"
    )
    totals: Counter = Counter()
    bad_counts = 0
    for name in documents:
        doc = corpus[name]
        try:
            read = read_document(parser, doc.path)
        except (ExtractionError, ScannedPdfError) as exc:
            print(f"{name:<34}FAILED: {exc}")
            bad_counts += 1
            continue
        _, seconds, cached = parser.parse_timed(doc.path)  # a cache hit by now: gives the time
        check = check_document(
            doc,
            read.pages,
            pdf_page_count(doc.path),
            evidence,
            key_pages.get((doc.workspace, doc.document), set()),
        )
        marker = "" if check.page_count_ok else "  <- PAGE COUNT DIFFERS FROM THE PDF"
        bad_counts += not check.page_count_ok
        s = check.statuses
        print(
            f"{name:<34}{f'{check.parsed_pages}/{check.pdf_pages}':>9}{check.evidence:>10}"
            f"{check.in_answer_key:>8}{s['match']:>7}{s['shifted']:>9}{s['elsewhere']:>11}"
            f"{s['not found']:>11}{seconds:>9.1f}{marker}"
        )
        totals.update(s)
        totals["evidence"] += check.evidence
        totals["in key"] += check.in_answer_key
        totals["pages"] += check.pdf_pages
        totals["seconds"] += seconds  # type: ignore[assignment]
        totals["from cache"] += cached
    print(
        f"{'TOTAL':<34}{totals['pages']:>9}{totals['evidence']:>10}{totals['in key']:>8}"
        f"{totals['match']:>7}{totals['shifted']:>9}{totals['elsewhere']:>11}"
        f"{totals['not found']:>11}{totals['seconds']:>9.1f}"
    )
    return 0 if not bad_counts and not totals["shifted"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parser bake-off tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    pages = commands.add_parser(
        "pages", help="check a parser's page numbers against the answer keys"
    )
    pages.add_argument("--parser", choices=sorted(PARSERS), required=True)
    pages.add_argument("--documents", nargs="+", required=True, help="document ids")
    pages.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    args = parser.parse_args(argv)
    if args.command == "pages":
        return run_pages(args.parser, args.documents, args.cache_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
