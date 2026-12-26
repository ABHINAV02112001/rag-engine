"""Parser bake-off tools: ``uv run --group bakeoff python -m eval.bakeoff pages ...``.

``pages``: the page-number check. Every question in the answer keys says on which PDF page its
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

``plan``: the free dry run of the bake-off. It lists the documents, their pages and
questions, and estimates parse time and embedding cost for each parser. Nothing is sent to OpenAI.

``run``: the bake-off itself. Each parser reads the 15 documents; the pages are cut
into the same fixed 800-token chunks, embedded and stored in their own workspaces; every
answerable question is then searched (top 5) and scored with the same recall@5 and MRR as the
main harness. Retrieval only: there is no answer model and no judge. ``report`` writes the
results as eval/bakeoff.md.

``structure``, the structure-aware test: Docling's saved parses, cut along their headings and tables
by ``chunk_structured``, against pypdf with fixed chunks, under a decision rule fixed in advance
(see ``ADOPTION_MIN_GAIN``). By default it is a free dry run; the paid run needs ``--yes``.

Only counts are printed: never page text, evidence text or questions.
"""

import argparse
import dataclasses
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from eval.datasets import EvalQuestion, load_datasets
from eval.experiments.bakeoff_parsers import DOCLING_BATCH_PAGES, DoclingParser, PyMuPDF4LLMParser
from eval.metrics import recall_at_k, reciprocal_rank
from src.common.config import get_settings
from src.common.db import make_engine, make_session_factory
from src.common.interfaces import Parser
from src.common.types import PageText, ParsedDocument
from src.ingestion.cache import CachedParser, ParseCache, file_sha256
from src.ingestion.chunking import (
    EMBEDDING_MODEL,
    Chunk,
    TiktokenEncoder,
    chunk_pages,
    chunk_structured,
    chunk_structured_with_stats,
)
from src.ingestion.corpus import CORPORA, REPO_ROOT, CorpusDocument, load_corpus
from src.ingestion.embedder import EMBEDDING_PRICE_PER_MILLION, OpenAIEmbedder, cost_usd
from src.ingestion.ingest import ingest
from src.ingestion.parsers import ScannedPdfError, read_document
from src.ingestion.pdf_text import ExtractionError, PypdfParser
from src.retrieval.vector import as_retrieved, search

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

# The documents the three parsers are compared on: varied on purpose, every one with questions.
BAKEOFF_DOCUMENTS = [
    # golden set: a two-column paper, a plain-text framework, a report with charts and tables
    "lost-in-the-middle",
    "nist-ai-rmf-1-0",
    "fed-mpr-2026-07",
    # earnings releases: short and full of tables
    "ULTABEAUTY_2023Q4_EARNINGS",
    "MGMRESORTS_2022Q4_EARNINGS",
    "AMCOR_2023Q4_EARNINGS",
    "PEPSICO_2023Q1_EARNINGS",
    # an 8-K and 10-Qs
    "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30",
    "BESTBUY_2024Q2_10Q",
    "Pfizer_2023Q2_10Q",
    "3M_2023Q2_10Q",
    # 10-Ks of different sizes (American Express: the filing whose cleaning removed the most)
    "BESTBUY_2023_10K",
    "ADOBE_2022_10K",
    "AMD_2022_10K",
    "AMERICANEXPRESS_2022_10K",
]
RESULTS_DIR = REPO_ROOT / "eval" / "results" / "bakeoff"  # ignored by git
RESULTS_FILE = RESULTS_DIR / "results.json"
TIMING_FILE = RESULTS_DIR / "timing.json"
STRUCTURE_FILE = RESULTS_DIR / "structure.json"
STRUCTURE_PARSER = "docling-structure"  # label of the workspaces: Docling's text, cut by structure
SMALL_CHUNK_TOKENS = 100  # the dry run counts chunks smaller than this
BATCH_CHECK_FILE = RESULTS_DIR / "batch_check.json"
# The first identity check, made before batches overlapped by a page: it is the evidence for
# Docling's page-break behaviour described in the report.
BATCH_CHECK_NO_OVERLAP_FILE = RESULTS_DIR / "batch_check_no_overlap.json"
# Documents re-parsed in small batches and compared with their whole-document parse: a table
# document, a two-column paper (both with batches that cut through the document several times)
# and a prose document at the real batch size.
BATCH_CHECKS = (
    ("ULTABEAUTY_2023Q4_EARNINGS", 4),
    ("lost-in-the-middle", 5),
    ("nist-ai-rmf-1-0", DOCLING_BATCH_PAGES),
)
REPORT_FILE = REPO_ROOT / "eval" / "bakeoff.md"
RUN_ORDER = ("pypdf", "pymupdf4llm", "docling")  # the slow one last, on an otherwise idle machine
TOP_K = 5
DEFAULT_MAX_COST_USD = 0.15
# A FinanceBench question counts as a table question when its evidence page is at least this
# share numbers (a quarter of its words): a financial statement or a results table.
TABLE_NUMERIC_SHARE = 0.25
# A parse counts as disturbed when other programs used more than this much of the computer,
# in percentage points of all cores, on average or at some second.
# The run stops, with its progress saved, if the memory free for programs falls below this.
MIN_FREE_MEMORY_GB = 1.5
EXIT_LOW_MEMORY = 75
DISTURBED_MEAN_POINTS = 5.0
DISTURBED_MAX_POINTS = 30.0
QUESTION_TOKENS = 30  # a generous guess for the length of one question, in tokens
UNMEASURED_TOKEN_RATIO = 1.25  # used for a parser with no cached parse yet (Markdown adds marks)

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


# --- the dry run (nothing is sent to OpenAI) ---------------------------------------------------


def question_counts(documents: Sequence[str]) -> dict[str, tuple[int, int]]:
    """For each document: (answerable questions, unanswerable questions) in our two files."""
    counts = {d: [0, 0] for d in documents}
    for workspace in CORPORA:
        raw = json.loads(CORPORA[workspace].read_text(encoding="utf-8"))
        for question in raw["questions"]:
            if question["document"] in counts:
                counts[question["document"]][0 if question["pages"] else 1] += 1
    return {d: (a, u) for d, (a, u) in counts.items()}


def token_ratio(pairs: Sequence[tuple[int, int]], default: float = UNMEASURED_TOKEN_RATIO) -> float:
    """Tokens of a parser's text per token of pypdf's text, from documents parsed both ways."""
    reference = sum(base for _, base in pairs)
    return sum(parser for parser, _ in pairs) / reference if reference else default


def seconds_per_page(timed: Sequence[tuple[float, int]]) -> tuple[float, float, float] | None:
    """(overall, fastest document, slowest document) seconds per page, or None if nothing timed."""
    timed = [(seconds, pages) for seconds, pages in timed if pages]
    if not timed:
        return None
    each = [seconds / pages for seconds, pages in timed]
    return sum(s for s, _ in timed) / sum(p for _, p in timed), min(each), max(each)


def chunk_token_total(pages: Sequence[PageText], encoder: TiktokenEncoder) -> int:
    """Tokens the fixed 800/100 chunks of these pages would cost to embed."""
    return sum(c.token_count for c in chunk_pages([(p.page, p.text) for p in pages], encoder))


def run_plan(cache_dir: Path | None) -> int:
    corpus = {d.document: d for d in load_corpus()}
    missing = [d for d in BAKEOFF_DOCUMENTS if d not in corpus or not corpus[d].path.exists()]
    if missing:
        print(f"document not available: {missing[0]}")
        return 2
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    questions = question_counts(BAKEOFF_DOCUMENTS)
    encoder = TiktokenEncoder()
    pypdf = CachedParser(PypdfParser(), cache)

    print("BAKE-OFF DRY RUN: nothing is embedded, nothing is sent to OpenAI, nothing is paid\n")
    header = (
        f"{'document':<42}{'pages':>6}{'answerable':>11}{'unanswerable':>13}{'pypdf tokens':>14}"
    )
    print(header)
    rows = []
    for name in BAKEOFF_DOCUMENTS:
        doc = corpus[name]
        pages = read_document(pypdf, doc.path).pages
        tokens = chunk_token_total(pages, encoder)
        answerable, unanswerable = questions[name]
        rows.append((doc, len(pages), tokens, answerable, unanswerable))
        print(f"{name:<42}{len(pages):>6}{answerable:>11}{unanswerable:>13}{tokens:>14,}")
    total_pages = sum(r[1] for r in rows)
    total_tokens = sum(r[2] for r in rows)
    total_answerable = sum(r[3] for r in rows)
    total_unanswerable = sum(r[4] for r in rows)
    label = f"TOTAL ({len(rows)} documents)"
    print(
        f"{label:<42}{total_pages:>6}{total_answerable:>11}"
        f"{total_unanswerable:>13}{total_tokens:>14,}"
    )
    all_questions = total_answerable + total_unanswerable
    print(f"questions on these documents: {all_questions} of 197 in the question files")

    print("\nper parser: how much is already parsed, and what the whole list is expected to take")
    print(
        f"{'parser':<14}{'parsed':>8}{'s/page (fastest-slowest)':>28}{'parse time':>12}"
        f"{'tokens':>12}{'embedding cost':>16}"
    )
    grand_cost = 0.0
    for name in ("pypdf", "docling", "pymupdf4llm"):
        parser = pypdf if name == "pypdf" else CachedParser(PARSERS[name](), cache)
        timed, ratios = [], []
        for doc, _, base_tokens, _, _ in rows:
            entry = cache.get(file_sha256(doc.path), parser.name)
            if entry is None:
                continue
            timed.append((entry.seconds, len(entry.document.pages)))
            ratios.append(
                (chunk_token_total(read_document(parser, doc.path).pages, encoder), base_tokens)
            )
        speed = seconds_per_page(timed)
        tokens = round(total_tokens * token_ratio(ratios))
        cost = cost_usd(tokens)
        grand_cost += cost
        speed_text = f"{speed[0]:.2f} ({speed[1]:.2f}-{speed[2]:.2f})" if speed else "not measured"
        hours = f"{speed[0] * total_pages / 3600:.2f} h" if speed else "unknown"
        if len(timed) == len(rows):
            note = ""
        elif ratios:
            note = f"  (token ratio measured on {len(ratios)} documents)"
        else:
            note = f"  (token ratio assumed: x{UNMEASURED_TOKEN_RATIO})"
        print(
            f"{name:<14}{f'{len(timed)}/{len(rows)}':>8}{speed_text:>28}{hours:>12}"
            f"{tokens:>12,}{'$' + format(cost, '.4f'):>16}{note}"
        )
    question_cost = cost_usd(all_questions * QUESTION_TOKENS * 3)
    grand_cost += question_cost
    print(f"questions, embedded once per parser: about ${question_cost:.4f}")
    print(
        f"TOTAL bake-off embedding cost: about ${grand_cost:.4f} "
        f"(${EMBEDDING_PRICE_PER_MILLION} per million tokens; no answer model, no judge)"
    )

    docling_name = DoclingParser().name
    everything = [d for d in load_corpus() if d.path.exists()]
    corpus_pages = sum(pdf_page_count(d.path) for d in everything)
    measured = []
    for d in everything:
        entry = cache.get(file_sha256(d.path), docling_name)
        if entry is not None:
            measured.append((entry.seconds, len(entry.document.pages)))
    speed = seconds_per_page(measured)
    if speed:
        print(
            f"\nDocling over all {len(everything)} documents ({corpus_pages:,} pages), "
            f"from {len(measured)} parsed documents:"
        )
        for kind, value in (("fastest", speed[1]), ("overall", speed[0]), ("slowest", speed[2])):
            print(
                f"  at the {kind} measured speed ({value:.2f} s/page): "
                f"{value * corpus_pages / 3600:.1f} hours"
            )
    return 0


# --- the run: parse, embed, score --------------------------------------------------------------


def numeric_share(text: str) -> float:
    """The share of the words of a text that are numbers such as 5,363 or (1,488) or 12.5%."""
    tokens = re.findall(r"[A-Za-z0-9$%.,()\-]+", text)
    numeric = [t for t in tokens if re.fullmatch(r"[$(]*-?[0-9][0-9,.]*[)%]*", t)]
    return len(numeric) / max(len(tokens), 1)


def table_question_ids(questions: Sequence[EvalQuestion]) -> set[str]:
    """Questions about tables: the golden set's table_lookup type, and FinanceBench questions
    whose evidence page is mostly numbers. Judged on FinanceBench's own reference text, which no
    parser produced, so every parser is split the same way."""
    ids = {q.id for q in questions if q.type == "table_lookup"}
    if FINANCEBENCH_SOURCE.exists():
        with FINANCEBENCH_SOURCE.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                share = max(numeric_share(e["evidence_text_full_page"]) for e in row["evidence"])
                if share >= TABLE_NUMERIC_SHARE:
                    ids.add("fb-" + row["financebench_id"].rsplit("_", 1)[1])
    return ids


def workspace_name(parser_name: str, dataset: str) -> str:
    """Each parser keeps its chunks in its own workspaces: golden documents apart from filings,
    as in the main evaluation, where a golden question searches only the golden documents."""
    return f"bakeoff-{parser_name}-{dataset}"


def free_memory_gb() -> float:
    """Memory available to programs right now, in GB (2**30 bytes), as Task Manager shows it."""
    import psutil

    return psutil.virtual_memory().available / 2**30


def stop_for_memory(free_gb: float) -> None:
    """End the process at once, so the computer does not run out. Everything finished is saved:
    each document is in the parse cache and the database before the next one starts."""
    print(
        f"\nSTOPPED: free memory fell to {free_gb:.1f} GB (the limit is {MIN_FREE_MEMORY_GB} GB). "
        "Progress is saved: every finished document is in the cache and the database. "
        "Run the same command again, without --reset, to continue.",
        flush=True,
    )
    os._exit(EXIT_LOW_MEMORY)


class MemoryGuard:
    """Watches free memory every second and stops the run before the computer runs out."""

    def __init__(
        self,
        minimum_gb: float = MIN_FREE_MEMORY_GB,
        interval: float = 1.0,
        read: Callable[[], float] = free_memory_gb,
        on_low: Callable[[float], None] = stop_for_memory,
    ) -> None:
        self.minimum_gb = minimum_gb
        self.interval = interval
        self._read = read
        self._on_low = on_low
        self.lowest_gb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            free = self._read()
            self.lowest_gb = free if self.lowest_gb is None else min(self.lowest_gb, free)
            if free < self.minimum_gb:
                self._on_low(free)
                return
            self._stop.wait(self.interval)

    def start(self) -> "MemoryGuard":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


class CpuMonitor:
    """Measures, while it runs, how busy the computer is with work other than ours.

    Every second: the whole computer's CPU use minus this process's share of it, in percentage
    points of all cores. A parse is only honestly timed if this stays near zero.
    """

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.samples: list[float] = []
        self.peak_rss = 0  # bytes: the most memory this process held at a sample
        self.lowest_free: int | None = None  # bytes: the least memory free for programs
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "CpuMonitor":
        import psutil

        self._psutil = psutil
        self._process = psutil.Process()
        self._cores = psutil.cpu_count() or 1
        psutil.cpu_percent(None)  # the first reading is meaningless; this starts the clock
        self._process.cpu_percent(None)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()  # one last reading, so even a parse shorter than the interval has one

    def _sample(self) -> None:
        whole = self._psutil.cpu_percent(None)
        ours = self._process.cpu_percent(None) / self._cores
        self.samples.append(max(0.0, whole - ours))
        self.peak_rss = max(self.peak_rss, self._process.memory_info().rss)
        free = self._psutil.virtual_memory().available
        self.lowest_free = free if self.lowest_free is None else min(self.lowest_free, free)

    @property
    def peak_rss_gb(self) -> float | None:
        return round(self.peak_rss / 2**30, 2) if self.peak_rss else None

    @property
    def lowest_free_gb(self) -> float | None:
        return round(self.lowest_free / 2**30, 2) if self.lowest_free is not None else None

    def process_peak_gb(self) -> float | None:
        """The most memory this process has held since it started (Windows keeps this itself)."""
        info = self._process.memory_info()
        peak = getattr(info, "peak_wset", None) or info.rss
        return round(peak / 2**30, 2)

    @property
    def mean(self) -> float | None:
        return round(sum(self.samples) / len(self.samples), 2) if self.samples else None

    @property
    def peak(self) -> float | None:
        return round(max(self.samples), 2) if self.samples else None


def is_disturbed(mean: float | None, peak: float | None) -> bool | None:
    """True/False, or None when nobody measured (the parse came from an earlier session)."""
    if mean is None or peak is None:
        return None
    return mean > DISTURBED_MEAN_POINTS or peak > DISTURBED_MAX_POINTS


def load_timing() -> dict:
    try:
        return json.loads(TIMING_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_timing(state: dict) -> None:
    TIMING_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = TIMING_FILE.with_name(f"{TIMING_FILE.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(temporary, TIMING_FILE)


def forget_timing(
    parser_names: Sequence[str], docs: Sequence[CorpusDocument], cache: ParseCache
) -> None:
    """Throw away these parsers' saved parses and timings, so the next run parses and times them
    again. The chunks already embedded stay: the parsers give the same text again."""
    state = load_timing()
    for name in parser_names:
        parser = PARSERS[name]()
        for doc in docs:
            cache.path_for(file_sha256(doc.path), parser.name).unlink(missing_ok=True)
        state.pop(parser.name, None)
    save_timing(state)


def parse_phase(
    parser_name: str,
    docs: Sequence[CorpusDocument],
    cache: ParseCache,
    say: Callable[[str], None],
    free_memory: Callable[[], float] = free_memory_gb,
) -> list[str]:
    """Parse every document (the cache makes this resumable) and record how long each took.

    Returns the documents that could not be read. Nothing else runs on purpose during a parse.
    """
    parser = CachedParser(PARSERS[parser_name](), cache)
    state = load_timing()
    entries = state.setdefault(parser.name, {})
    todo = [d for d in docs if cache.get(file_sha256(d.path), parser.name) is None]
    warm_up = getattr(parser.parser, "warm_up", None)
    if todo and warm_up:
        started = time.perf_counter()
        warm_up()  # the models load here, before any document is timed
        say(
            f"{parser.name}: libraries and models loaded in {time.perf_counter() - started:.1f}s "
            "(not timed)"
        )
    failed = []
    for number, doc in enumerate(docs, start=1):
        label = f"[{number}/{len(docs)}] {doc.document}"
        try:
            with CpuMonitor() as monitor:
                document, seconds, cached = parser.parse_timed(doc.path)
        except (ExtractionError, OSError) as exc:
            say(f"{label}: FAILED ({type(exc).__name__})")
            failed.append(doc.document)
            continue
        if cached and doc.document in entries:
            say(f"{label}: already parsed")
            continue
        entries[doc.document] = {
            "seconds": seconds,
            "pages": len(document.pages),
            # a parse from the cache without a record was made in an earlier session: unmeasured
            "other_cpu_mean": None if cached else monitor.mean,
            "other_cpu_peak": None if cached else monitor.peak,
            "free_gb_after": round(free_memory(), 2),
            "peak_rss_gb": None if cached else monitor.peak_rss_gb,
            "process_peak_gb": None if cached else monitor.process_peak_gb(),
            "lowest_free_gb": None if cached else monitor.lowest_free_gb,
            # None: the whole file in one go (the first 11 Docling documents, and other parsers)
            "batch_pages": None if cached else getattr(parser.parser, "batch_pages", None),
        }
        save_timing(state)
        flag = ""
        if not cached and is_disturbed(monitor.mean, monitor.peak):
            flag = (
                f"  DISTURBED (other programs used {monitor.mean}% on average, "
                f"up to {monitor.peak}%)"
            )
        say(
            f"{label}: {len(document.pages)} pages in {seconds:.1f}s "
            f"= {seconds / max(len(document.pages), 1):.2f} s/page{flag} "
            f"| free memory {free_memory():.1f} GB"
        )
    return failed


def ingest_phase(
    parser_name: str,
    docs: Sequence[CorpusDocument],
    cache: ParseCache,
    embedder: OpenAIEmbedder,
    budget_usd: float,
    say: Callable[[str], None],
):
    """Chunk, embed and store the parser's pages. Already stored documents are skipped."""
    parser = CachedParser(PARSERS[parser_name](), cache)
    mine = [
        CorpusDocument(
            workspace_name(parser_name, d.workspace.removeprefix("eval-")), d.document, d.path
        )
        for d in docs
    ]
    return ingest(
        mine,
        session_factory=make_session_factory(make_engine()),
        embedder=embedder,
        dry_run=False,
        workers=1,
        parser=parser,
        max_cost_usd=budget_usd,
        progress=say,
    )


def score_rows(
    parser_name: str,
    questions: Sequence[EvalQuestion],
    vectors: Sequence[Sequence[float]],
    table_ids: set[str],
) -> list[dict]:
    """Search each answerable question in this parser's workspace and score the top 5."""
    factory = make_session_factory(make_engine())
    rows = []
    for question, vector in zip(questions, vectors, strict=True):
        with factory() as session:
            hits = search(
                session,
                workspace_id=workspace_name(parser_name, question.dataset),
                query_embedding=vector,
                embedding_model=EMBEDDING_MODEL,
                k=TOP_K,
            )
        chunks = as_retrieved(hits)
        recall = recall_at_k(question.document, question.pages, chunks, TOP_K)
        rows.append(
            {
                "id": question.id,
                "dataset": question.dataset,
                "document": question.document,
                "type": question.type,
                "table": question.id in table_ids,
                "recall": recall,
                "rr": reciprocal_rank(question.document, question.pages, chunks, TOP_K),
            }
        )
    return rows


GROUPS: dict[str, Callable[[dict], bool]] = {
    "all": lambda r: True,
    "golden": lambda r: r["dataset"] == "golden",
    "financebench": lambda r: r["dataset"] == "financebench",
    "table": lambda r: r["table"],
    "text": lambda r: not r["table"],
}


def summarize_rows(rows: Sequence[dict]) -> dict[str, dict]:
    """recall@5, MRR and 'at least one right page in the top 5' for each group of questions."""
    out = {}
    for group, belongs in GROUPS.items():
        picked = [r for r in rows if belongs(r)]
        n = len(picked)
        out[group] = {
            "n": n,
            "recall": sum(r["recall"] for r in picked) / n if n else None,
            "mrr": sum(r["rr"] for r in picked) / n if n else None,
            "hits": sum(r["recall"] > 0 for r in picked),
        }
    return out


def compare_rows(a: Sequence[dict], b: Sequence[dict]) -> dict[str, int]:
    """Question by question: how often A found more of the right pages than B, and the reverse."""
    first = {r["id"]: r["recall"] for r in a}
    second = {r["id"]: r["recall"] for r in b}
    ids = first.keys() & second.keys()
    return {
        "a_better": sum(first[i] > second[i] for i in ids),
        "b_better": sum(first[i] < second[i] for i in ids),
        "same": sum(first[i] == second[i] for i in ids),
    }


def time_stats(entries: Sequence[dict]) -> dict:
    """Seconds per page over the documents of one parser, and how many timings were disturbed."""
    timed = [e for e in entries if e["pages"]]
    per_page = [e["seconds"] / e["pages"] for e in timed]
    flags = [is_disturbed(e.get("other_cpu_mean"), e.get("other_cpu_peak")) for e in timed]
    return {
        "documents": len(timed),
        "pages": sum(e["pages"] for e in timed),
        "seconds": sum(e["seconds"] for e in timed),
        "overall": sum(e["seconds"] for e in timed) / sum(e["pages"] for e in timed)
        if timed
        else None,
        "mean_of_documents": statistics.fmean(per_page) if per_page else None,
        "stdev": statistics.pstdev(per_page) if per_page else None,
        "fastest": min(per_page) if per_page else None,
        "slowest": max(per_page) if per_page else None,
        "disturbed": sum(f is True for f in flags),
        "unmeasured": sum(f is None for f in flags),
        "worst_other_cpu": max((e.get("other_cpu_peak") or 0.0 for e in timed), default=0.0),
        "memory_measured": sum(e.get("process_peak_gb") is not None for e in timed),
        "process_peak_gb": max(
            (e["process_peak_gb"] for e in timed if e.get("process_peak_gb") is not None),
            default=None,
        ),
        "lowest_free_gb": min(
            (e["lowest_free_gb"] for e in timed if e.get("lowest_free_gb") is not None),
            default=None,
        ),
        "in_batches": sum(e.get("batch_pages") is not None for e in timed),
    }


def word_counts(text: str) -> Counter:
    return Counter(_WORD.findall(text.lower()))


def characters(counts: Counter) -> int:
    return sum(len(word) * n for word, n in counts.items())


def lacks(reference: Counter, mine: Counter, excused: Counter | None = None) -> int:
    """Characters of words that the reference has and this text does not (word order ignored).

    ``excused`` words, such as Docling's page headers and footers, were left out on purpose and
    are not counted.
    """
    total = 0
    for word, n in reference.items():
        missing = n - mine.get(word, 0) - (excused.get(word, 0) if excused else 0)
        if missing > 0:
            total += missing * len(word)
    return total


def lack_matrix(texts: dict[str, dict[str, tuple[str, str]]]) -> dict:
    """For every pair: characters that parser A lacks compared with parser B, over all documents.

    ``texts[parser][document] = (text, left_out)``. The result is
    ``matrix[A][B] = {"lacks": characters, "of": B's characters, "on_purpose": part of "lacks"
    that A deliberately left out}``.
    """
    names = list(texts)
    matrix: dict = {a: {} for a in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            total = reference = unexplained = 0
            for document, (b_text, _) in texts[b].items():
                mine = word_counts(texts[a][document][0])
                left_out = word_counts(texts[a][document][1])
                theirs = word_counts(b_text)
                total += lacks(theirs, mine)
                unexplained += lacks(theirs, mine, excused=left_out)
                reference += characters(theirs)
            matrix[a][b] = {"lacks": total, "of": reference, "on_purpose": total - unexplained}
    return matrix


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
    }


def run_bakeoff(
    max_cost_usd: float, cache_dir: Path | None, reset: bool, retime: Sequence[str] = ()
) -> int:
    key = get_settings().openai_api_key
    if key is None:
        print("OPENAI_API_KEY is not set in .env")
        return 2
    corpus = {d.document: d for d in load_corpus()}
    docs = [corpus[name] for name in BAKEOFF_DOCUMENTS]
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    questions = [
        q for q in load_datasets(["golden", "financebench"]) if q.document in BAKEOFF_DOCUMENTS
    ]
    answerable = [q for q in questions if not q.is_unanswerable]
    table_ids = table_question_ids(answerable)
    embedder = OpenAIEmbedder(key)
    say = lambda message: print(message, flush=True)  # noqa: E731

    start_gb = free_memory_gb()
    say(f"free memory at start: {start_gb:.1f} GB (the run stops below {MIN_FREE_MEMORY_GB} GB)")
    if start_gb < MIN_FREE_MEMORY_GB:
        say("STOPPED: not enough free memory to start. Close other programs and run it again.")
        return 3
    guard = MemoryGuard().start()
    if retime:
        forget_timing(retime, docs, cache)
        say(f"timings of {', '.join(retime)} will be measured again")

    engine = make_engine()
    if reset:
        from sqlalchemy import text

        with engine.begin() as connection:
            removed = connection.execute(
                text("DELETE FROM documents WHERE workspace_id LIKE 'bakeoff-%'")
            )
        say(f"reset: removed {removed.rowcount} bake-off documents (and their chunks)")

    spent_tokens = 0
    failures: dict[str, list[str]] = {}
    for name in RUN_ORDER:
        say(f"\n=== {name}: parse")
        failures[name] = parse_phase(name, docs, cache, say)
        say(f"=== {name}: embed and store")
        budget = max_cost_usd - cost_usd(spent_tokens)
        if budget <= 0:
            say("STOPPED: the cost cap is used up")
            return 1
        result = ingest_phase(name, docs, cache, embedder, budget, say)
        spent_tokens += sum(w.billed_tokens for w in result.workspaces.values())
        say(f"spent so far: ${cost_usd(spent_tokens):.4f} of ${max_cost_usd:.2f}")
        if result.stopped_because:
            say(f"STOPPED: {result.stopped_because}")
            return 1
        for w in result.workspaces.values():
            failures[name] += [f"{d}: {reason}" for d, reason in w.failed]

    say("\n=== questions")
    encoder = TiktokenEncoder()
    question_tokens = sum(len(encoder.encode(q.question)) for q in answerable)
    if cost_usd(spent_tokens + question_tokens) > max_cost_usd:
        say("STOPPED: embedding the questions would pass the cost cap")
        return 1
    embedded = embedder.embed_batch([q.question for q in answerable])
    spent_tokens += embedded.billed_tokens
    say(f"{len(answerable)} questions embedded; total spent ${cost_usd(spent_tokens):.4f}")

    say("=== scoring and analysis")
    timing = load_timing()
    texts: dict[str, dict[str, tuple[str, str]]] = {}
    parsers_out: dict[str, dict] = {}
    evidence = load_evidence()
    key_pages = answer_key_pages()
    for name in RUN_ORDER:
        parser = CachedParser(PARSERS[name](), cache)
        texts[name] = {}
        checks: Counter = Counter()
        page_count_ok = 0
        removed = without_text = 0
        for doc in docs:
            read = read_document(parser, doc.path)
            texts[name][doc.document] = (
                "\n".join(p.text for p in read.pages),
                "\n".join(p.left_out for p in read.pages),
            )
            check = check_document(
                doc,
                read.pages,
                pdf_page_count(doc.path),
                evidence,
                key_pages.get((doc.workspace, doc.document), set()),
            )
            checks.update(check.statuses)
            checks["evidence"] += check.evidence
            page_count_ok += check.page_count_ok
            removed += read.report.characters_removed
            without_text += read.report.pages_without_text
        rows = score_rows(name, answerable, embedded.vectors, table_ids)
        parsers_out[name] = {
            "name": parser.name,
            "retrieval": summarize_rows(rows),
            "rows": rows,
            "timing": time_stats(list(timing.get(parser.name, {}).values())),
            "timing_by_document": timing.get(parser.name, {}),
            "page_check": {
                "documents_with_right_page_count": page_count_ok,
                "documents": len(docs),
                **{
                    k: checks[k] for k in ("evidence", "match", "shifted", "elsewhere", "not found")
                },
            },
            "cleaning": {"characters_removed": removed, "pages_without_text": without_text},
            "failed": failures[name],
        }
    out = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": git_state(),
        "documents": list(BAKEOFF_DOCUMENTS),
        "questions": {
            "total": len(questions),
            "answerable": len(answerable),
            "table": len(table_ids & {q.id for q in answerable}),
        },
        "top_k": TOP_K,
        "spent_usd": cumulative_spend_usd(embedded.billed_tokens),
        "spent_this_run_usd": cost_usd(spent_tokens),
        "max_cost_usd": max_cost_usd,
        "docling_batches": {
            "batch_pages": DOCLING_BATCH_PAGES,
            "identity_check": json.loads(BATCH_CHECK_FILE.read_text(encoding="utf-8"))
            if BATCH_CHECK_FILE.exists()
            else None,
            "page_break_check": json.loads(BATCH_CHECK_NO_OVERLAP_FILE.read_text(encoding="utf-8"))
            if BATCH_CHECK_NO_OVERLAP_FILE.exists()
            else None,
        },
        "memory": {
            "at_start_gb": round(start_gb, 2),
            "lowest_gb": round(guard.lowest_gb, 2) if guard.lowest_gb is not None else None,
            "stop_below_gb": MIN_FREE_MEMORY_GB,
        },
        "parsers": parsers_out,
        "lacks": lack_matrix(texts),
        "paired": {
            f"{a} vs {b}": compare_rows(parsers_out[a]["rows"], parsers_out[b]["rows"])
            for i, a in enumerate(RUN_ORDER)
            for b in RUN_ORDER[i + 1 :]
        },
    }
    guard.stop()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    say(
        f"results saved to {RESULTS_FILE} (ignored by git); spent ${out['spent_this_run_usd']:.4f} "
        f"in this run, ${out['spent_usd']:.4f} in all runs"
    )
    return 0


def cumulative_spend_usd(question_tokens: int) -> float:
    """Everything the bake-off has spent on embeddings, over all its runs.

    Every stored chunk was embedded and billed once, in whichever run stored it, so the tokens of
    all stored bake-off chunks, plus the questions' tokens, are the total. (A single run only
    knows what it spent itself.)
    """
    from sqlalchemy import text as sql_text

    with make_engine().connect() as connection:
        stored = connection.execute(
            sql_text(
                "SELECT coalesce(sum(token_count), 0) FROM chunks "
                "WHERE workspace_id LIKE 'bakeoff-%'"
            )
        ).scalar_one()
    return cost_usd(int(stored) + question_tokens)


def cleanup_bakeoff() -> int:
    from sqlalchemy import text

    with make_engine().begin() as connection:
        removed = connection.execute(
            text("DELETE FROM documents WHERE workspace_id LIKE 'bakeoff-%'")
        )
    print(f"removed {removed.rowcount} bake-off documents (and their chunks) from the database")
    return 0


# --- the structure-aware test -------------------------------------------------------------------


class CacheOnlyParser:
    """Docling's saved parse of a file. It never parses: a file without one is an error."""

    def __init__(self, cache: ParseCache) -> None:
        self.cache = cache
        self.name = DoclingParser().name

    def parse(self, path: Path) -> ParsedDocument:
        entry = self.cache.get(file_sha256(path), self.name)
        if entry is None:
            raise ExtractionError("no saved Docling parse for this file (this test never parses)")
        return entry.document


def size_summary(token_counts: Sequence[int]) -> dict:
    """How big the chunks are, in tokens."""
    if not token_counts:
        return {"chunks": 0, "median": None, "p90": None, "largest": None, "small": 0}
    ordered = sorted(token_counts)
    return {
        "chunks": len(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "largest": ordered[-1],
        "small": sum(t < SMALL_CHUNK_TOKENS for t in ordered),
    }


def coverage(pages: Sequence[PageText], chunks: Sequence[Chunk]) -> dict:
    """Is all the text of the pages still in the chunks? ``missing`` is the characters of words
    that are on the pages and in no chunk; ``added`` is characters of words that the chunks
    repeat or add (a table's caption and header on each piece, "part 2 of 4" labels)."""
    on_pages = word_counts("\n".join(p.text for p in pages))
    in_chunks = word_counts("\n".join(c.text for c in chunks))
    return {
        "missing": lacks(on_pages, in_chunks),
        "added": lacks(in_chunks, on_pages),
        "of": characters(on_pages),
    }


def structure_overview(pages: Sequence[PageText], encoder: TiktokenEncoder) -> dict:
    """What the structure-aware chunker does to one document, and the fixed chunker for contrast."""
    pairs = [(p.page, p.text) for p in pages]
    chunks, stats = chunk_structured_with_stats(pairs, encoder)
    fixed = chunk_pages(pairs, encoder)
    return {
        "pages": len(pages),
        "fixed_chunks": len(fixed),
        "fixed_tokens": sum(c.token_count for c in fixed),
        "tokens": sum(c.token_count for c in chunks),
        "sizes": size_summary([c.token_count for c in chunks]),
        "stats": dataclasses.asdict(stats),
        "coverage": coverage(pages, chunks),
        "with_section": sum(bool(c.section) for c in chunks),
    }


def _docling_pages(cache: ParseCache, document: CorpusDocument) -> list[PageText]:
    return read_document(CacheOnlyParser(cache), document.path).pages


def run_structure_plan(cache_dir: Path | None) -> int:
    """The free dry run: no parser, no OpenAI call, nothing stored."""
    corpus = {d.document: d for d in load_corpus()}
    docs = [corpus[name] for name in BAKEOFF_DOCUMENTS]
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    encoder = TiktokenEncoder()
    print("STRUCTURE-AWARE TEST, DRY RUN: nothing is parsed, embedded, stored or paid for\n")
    print(
        f"{'document':<42}{'pages':>6}{'chunks':>14}{'tokens':>20}{'tables':>8}{'split':>6}"
        f"{'<100':>6}"
    )
    totals = Counter()
    sizes: list[int] = []
    overviews = {}
    for doc in docs:
        try:
            pages = _docling_pages(cache, doc)
        except (ExtractionError, ScannedPdfError) as exc:
            print(f"{doc.document}: {exc}")
            return 2
        overview = structure_overview(pages, encoder)
        overviews[doc.document] = overview
        stats, size = overview["stats"], overview["sizes"]
        chunks = f"{overview['fixed_chunks']} -> {size['chunks']}"
        tokens = f"{overview['fixed_tokens']:,} -> {overview['tokens']:,}"
        print(
            f"{doc.document:<42}{overview['pages']:>6}{chunks:>14}{tokens:>20}"
            f"{stats['tables']:>8}{stats['tables_split']:>6}{size['small']:>6}"
        )
        totals.update(
            pages=overview["pages"],
            fixed_chunks=overview["fixed_chunks"],
            chunks=size["chunks"],
            fixed_tokens=overview["fixed_tokens"],
            tokens=overview["tokens"],
            small=size["small"],
            with_section=overview["with_section"],
            missing=overview["coverage"]["missing"],
            added=overview["coverage"]["added"],
            of=overview["coverage"]["of"],
            **{k: v for k, v in stats.items()},
        )
        sizes.extend(
            c.token_count for c in chunk_structured([(p.page, p.text) for p in pages], encoder)
        )
    print(
        f"{'TOTAL':<42}{totals['pages']:>6}"
        f"{str(totals['fixed_chunks']) + ' -> ' + str(totals['chunks']):>14}"
        f"{format(totals['fixed_tokens'], ',') + ' -> ' + format(totals['tokens'], ','):>20}"
        f"{totals['tables']:>8}{totals['tables_split']:>6}{totals['small']:>6}"
    )
    size = size_summary(sizes)
    print(
        f"\nchunk sizes (tokens): median {size['median']:.0f}, 90th percentile {size['p90']}, "
        f"largest {size['largest']}; {size['small']} chunks under {SMALL_CHUNK_TOKENS} tokens"
    )
    print(
        f"headings {totals['headings']}, tables {totals['tables']} "
        f"({totals['tables_split']} over the limit, cut into {totals['table_pieces']} pieces; "
        f"{totals['rows_split']} single rows cut by tokens), paragraphs cut at sentence ends: "
        f"{totals['paragraphs_split']}"
    )
    print(
        f"chunks with a section path: {totals['with_section']} of {totals['chunks']}; text of the "
        f"pages missing from the chunks: {totals['missing']:,} characters of {totals['of']:,}; "
        f"added by the chunks (repeated table headers and part labels): {totals['added']:,}"
    )
    question_tokens = sum(
        len(encoder.encode(q.question))
        for q in load_datasets(["golden", "financebench"])
        if q.document in BAKEOFF_DOCUMENTS and not q.is_unanswerable
    )
    cost = cost_usd(totals["tokens"] + question_tokens)
    print(
        f"\nthe paid run would embed {totals['tokens']:,} tokens of chunks and "
        f"{question_tokens:,} of questions: about ${cost:.4f} "
        f"(${EMBEDDING_PRICE_PER_MILLION} per million tokens; cap ${DEFAULT_MAX_COST_USD:.2f})"
    )
    print(
        f"decision rule: adopt Docling only if recall@5 over all questions is at least "
        f"{int(ADOPTION_MIN_GAIN * 100)} points above pypdf's and the golden set is not below it"
    )
    return 0


def format_verdict(verdict: dict) -> str:
    return (
        f"overall recall@5 {verdict['gain_all'] * 100:+.1f} points against pypdf "
        f"(needs at least +{ADOPTION_MIN_GAIN * 100:.0f}): "
        f"{'yes' if verdict['big_enough'] else 'no'}; "
        f"golden recall@5 {verdict['gain_golden'] * 100:+.1f} points "
        f"(needs at least 0): {'yes' if verdict['golden_kept'] else 'no'}. "
        + (
            "VERDICT: Docling is adopted for the full parse."
            if verdict["adopt"]
            else 'VERDICT: "no gain, dropped": pypdf is kept for now.'
        )
    )


def run_structure(max_cost_usd: float, cache_dir: Path | None, rerun: bool) -> int:
    """The paid run: embed the structure-aware chunks, score them, and apply the decision rule."""
    key = get_settings().openai_api_key
    if key is None:
        print("OPENAI_API_KEY is not set in .env")
        return 2
    if STRUCTURE_FILE.exists() and not rerun:
        print(
            "The structure-aware test has already been run (its results are saved). It is run "
            "once: use --rerun only to repeat it on purpose."
        )
        return 2
    corpus = {d.document: d for d in load_corpus()}
    docs = [corpus[name] for name in BAKEOFF_DOCUMENTS]
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    questions = [
        q for q in load_datasets(["golden", "financebench"]) if q.document in BAKEOFF_DOCUMENTS
    ]
    answerable = [q for q in questions if not q.is_unanswerable]
    table_ids = table_question_ids(answerable)
    embedder = OpenAIEmbedder(key)
    say = lambda message: print(message, flush=True)  # noqa: E731
    encoder = TiktokenEncoder()

    mine = [
        CorpusDocument(
            workspace_name(STRUCTURE_PARSER, d.workspace.removeprefix("eval-")), d.document, d.path
        )
        for d in docs
    ]
    say("=== embed and store the structure-aware chunks")
    result = ingest(
        mine,
        session_factory=make_session_factory(make_engine()),
        embedder=embedder,
        dry_run=False,
        workers=1,
        parser=CacheOnlyParser(cache),
        chunker=chunk_structured,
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

    say("=== scoring (all arms use the same question vectors)")
    arms = {}
    for name in ("pypdf", "docling", STRUCTURE_PARSER):
        rows = score_rows(name, answerable, embedded.vectors, table_ids)
        arms[name] = {"retrieval": summarize_rows(rows), "rows": rows}
    verdict = adoption_verdict(arms[STRUCTURE_PARSER]["retrieval"], arms["pypdf"]["retrieval"])
    overviews = [structure_overview(_docling_pages(cache, d), encoder) for d in docs]
    out = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": git_state(),
        "questions": {
            "answerable": len(answerable),
            "table": len(table_ids & {q.id for q in answerable}),
        },
        "arms": arms,
        "verdict": verdict,
        "paired": {
            f"{STRUCTURE_PARSER} vs {other}": compare_rows(
                arms[STRUCTURE_PARSER]["rows"], arms[other]["rows"]
            )
            for other in ("pypdf", "docling")
        },
        "chunks": {
            "documents": len(overviews),
            "chunks": sum(o["sizes"]["chunks"] for o in overviews),
            "tokens": sum(o["tokens"] for o in overviews),
            "small": sum(o["sizes"]["small"] for o in overviews),
            "tables": sum(o["stats"]["tables"] for o in overviews),
            "tables_split": sum(o["stats"]["tables_split"] for o in overviews),
            "rows_split": sum(o["stats"]["rows_split"] for o in overviews),
            "missing_characters": sum(o["coverage"]["missing"] for o in overviews),
        },
        "spent_usd": cost_usd(spent_tokens),
        "max_cost_usd": max_cost_usd,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STRUCTURE_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    header = ["arm", "recall@5 all", "golden", "financebench", "table", "text", "MRR all"]
    say("\n" + " | ".join(header))
    for name, arm in arms.items():
        r = arm["retrieval"]
        say(
            " | ".join(
                [name]
                + [
                    f"{r[g]['recall']:.3f}"
                    for g in ("all", "golden", "financebench", "table", "text")
                ]
                + [f"{r['all']['mrr']:.3f}"]
            )
        )
    say(format_verdict(verdict))
    say(f"spent ${out['spent_usd']:.4f} (cap ${max_cost_usd:.2f}); saved to {STRUCTURE_FILE}")
    return 0


# --- the batch identity check -------------------------------------------------------------------


def _characters_changed(a: str, b: str) -> int:
    """A rough size of a difference: positions that differ, plus the difference in length."""
    return sum(x != y for x, y in zip(a, b, strict=False)) + abs(len(a) - len(b))


def compare_pages(whole: Sequence[PageText], batched: Sequence[PageText]) -> dict:
    """Is the batched parse exactly the whole-document parse, page by page?

    A page is identical when its text, its left-out header and footer text and its error are
    exactly the same. Page numbers must be the same too, and absolute.
    """
    by_page = {p.page: p for p in batched}
    identical = 0
    differing = []
    for page in whole:
        other = by_page.get(page.page)
        if other is not None and (other.text, other.left_out, other.error) == (
            page.text,
            page.left_out,
            page.error,
        ):
            identical += 1
            continue
        text = other.text if other else ""
        left_out = other.left_out if other else ""
        differing.append(
            {
                "page": page.page,
                "characters_changed": _characters_changed(page.text, text)
                + _characters_changed(page.left_out, left_out),
                "text_whole": len(page.text),
                "text_batched": len(text),
                "left_out_whole": len(page.left_out),
                "left_out_batched": len(left_out),
            }
        )
    return {
        "pages": len(whole),
        "identical": identical,
        "same_page_numbers": [p.page for p in whole] == [p.page for p in batched],
        "differing": differing,
    }


def run_batchcheck(cache_dir: Path | None) -> int:
    """Parse documents in small batches and compare with their saved whole-document parse."""
    corpus = {d.document: d for d in load_corpus()}
    cache = ParseCache(cache_dir) if cache_dir else ParseCache()
    parser = DoclingParser()
    whole_name = parser.name
    report: dict = {"batch_pages": DOCLING_BATCH_PAGES, "documents": []}
    all_identical = True
    warmed_up = False
    for name, batch in BATCH_CHECKS:
        doc = corpus[name]
        entry = cache.get(file_sha256(doc.path), whole_name)
        if entry is None:
            print(f"{name}: no whole-document Docling parse in the cache to compare with")
            return 2
        if not warmed_up:
            parser.warm_up()
            warmed_up = True
        parser.batch_pages = batch
        started = time.perf_counter()
        batched = parser.parse(doc.path)
        seconds = time.perf_counter() - started
        result = compare_pages(entry.document.pages, batched.pages)
        batches = -(-len(batched.pages) // batch)
        ok = (
            result["identical"] == result["pages"]
            and result["same_page_numbers"]
            and len(batched.pages) == result["pages"]
        )
        all_identical &= ok
        print(
            f"{name:<32}{result['pages']:>3} pages in {batches} batches of {batch}: "
            f"{result['identical']} of {result['pages']} pages identical, page numbers "
            f"{'the same' if result['same_page_numbers'] else 'DIFFER'} ({seconds:.0f} s)"
        )
        for d in result["differing"][:20]:
            print(
                f"   page {d['page']}: about {d['characters_changed']} characters differ "
                f"(text {d['text_whole']} -> {d['text_batched']}, "
                f"left-out {d['left_out_whole']} -> {d['left_out_batched']})"
            )
        report["documents"].append(
            {"document": name, "batch_pages": batch, "batches": batches, **result}
        )
    report["all_identical"] = all_identical
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_CHECK_FILE.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ALL PAGES IDENTICAL" if all_identical else "DIFFERENCES FOUND")
    return 0 if all_identical else 1


# --- the report ---------------------------------------------------------------------------------

FULL_CORPUS_PAGES = 12_155  # the 87 documents of the two question sets

# The decision rule for the structure-aware test, fixed before the test was run. Docling is
# adopted for the full parse only if structure-aware Docling beats pypdf with fixed chunks by at
# least this much recall@5 over all answerable questions AND does not lose ground on the golden set.
ADOPTION_MIN_GAIN = 0.05


def adoption_verdict(structure: dict, baseline: dict) -> dict:
    """Apply the decision rule. Both arguments are ``summarize_rows`` results.

    Differences are compared after rounding to 6 decimals, so that exactly 5 points counts as 5.
    """
    gain_all = round(structure["all"]["recall"] - baseline["all"]["recall"], 6)
    gain_golden = round(structure["golden"]["recall"] - baseline["golden"]["recall"], 6)
    big_enough = gain_all >= ADOPTION_MIN_GAIN
    golden_kept = gain_golden >= 0
    return {
        "adopt": big_enough and golden_kept,
        "gain_all": gain_all,
        "gain_golden": gain_golden,
        "big_enough": big_enough,
        "golden_kept": golden_kept,
    }


def decision_rule_section(results: dict) -> list[str]:
    """The rule, written into the report before the test it governs is run."""
    base = results["parsers"]["pypdf"]["retrieval"]
    all_recall, golden_recall = base["all"]["recall"], base["golden"]["recall"]
    return [
        "## Next test and its decision rule (fixed before the test was run)\n",
        "Docling's headings and whole tables only matter with a chunker that uses them, and the "
        "full Docling parse of the 87 documents takes about 15 hours. So before paying for it, "
        "one cheaper test: **structure-aware Docling** against **pypdf with fixed chunks**, on "
        "the same 15 documents and the same 81 answerable questions, scored in the same way "
        f"(top {results['top_k']}, recall@5). It uses the Docling parses already saved, so "
        "nothing is parsed again. The structure-aware chunker splits on headings, keeps each "
        "table whole (a table over the size limit is split between rows, with its caption and "
        "header row repeated on each piece), and records the page numbers and the section path "
        "of every chunk.\n",
        "**The rule, written before the test was run and not to be changed after seeing its "
        "results:**\n",
        f"1. Docling is adopted for the full parse only if **both** hold: (a) its recall@5 over "
        f"all 81 questions is at least {int(ADOPTION_MIN_GAIN * 100)} points higher than pypdf's "
        f"({all_recall:.3f} above, so at least {all_recall + ADOPTION_MIN_GAIN:.3f}); and (b) "
        f"its recall@5 on the golden set is not lower than pypdf's ({golden_recall:.3f} above).",
        '2. Otherwise row 2 of the ablation table is recorded as **"no gain, dropped"** and '
        "pypdf is kept for now.",
        "3. MRR, the table questions on their own, speed and memory do not decide it. They are "
        "reported next to the verdict.\n",
        "The test is run once. Chunker settings are not tuned on its results.\n",
    ]


def _n(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"


def docling_batches_text(results: dict) -> str:
    """How Docling was run on long files, and the evidence that batching changes nothing."""
    info = results.get("docling_batches")
    if not info:
        return "whole documents at a time"
    timing = results["parsers"].get("docling", {}).get("timing", {})
    text = (
        f"{info['batch_pages']} pages at a time, to limit memory; "
        f"{timing.get('in_batches', 0)} of {timing.get('documents', 0)} documents were parsed "
        "that way and the rest as whole documents (the first run, before batching existed). "
        "Each batch also converts the page before and the page after it and discards them, so a "
        "paragraph that runs across a batch boundary is joined as in a whole-document parse"
    )
    check = info.get("identity_check")
    if check:
        pages = sum(d["pages"] for d in check["documents"])
        same = sum(d["identical"] for d in check["documents"])
        names = ", ".join(
            f"`{d['document']}` (batches of {d['batch_pages']})" for d in check["documents"]
        )
        text += (
            f". Checked against whole-document parsing on {names}: {same} of {pages} pages "
            "byte-identical (text and header/footer text), with the same absolute page numbers"
        )
    else:
        text += ". Not checked against whole-document parsing"
    return text


def page_break_rows(check: dict) -> tuple[list[list[str]], int, int]:
    """Rows for the pairs of neighbouring pages that differed, and counts of pages that differed
    and pages checked, from an identity check made without overlap between batches."""
    rows: list[list[str]] = []
    differing = pages = 0
    for document in check["documents"]:
        pages += document["pages"]
        differing += len(document["differing"])
        by_page = {d["page"]: d for d in document["differing"]}
        for page in sorted(by_page):
            if page + 1 in by_page and page - 1 not in by_page:
                first, second = by_page[page], by_page[page + 1]
                rows.append(
                    [
                        f"`{document['document']}`",
                        f"{page} / {page + 1}",
                        f"{first['text_whole']:,} to {first['text_batched']:,}",
                        f"{second['text_whole']:,} to {second['text_batched']:,}",
                        f"{abs(first['text_whole'] - first['text_batched']):,}",
                    ]
                )
    return rows, differing, pages


def page_break_section(results: dict) -> list[str]:
    """The known limitation of Docling's page-by-page text, with the numbers that show it."""
    check = (results.get("docling_batches") or {}).get("page_break_check")
    if not check:
        return []
    rows, differing, pages = page_break_rows(check)
    lines = [
        "## Known limitation: Docling files a paragraph under the page where it starts\n",
        "When a paragraph runs across a page break, a whole-document Docling parse keeps it in one "
        "piece and puts all of it on the page where it starts. Its text for the next page is then "
        "missing the first lines of that page. pypdf and PyMuPDF4LLM read each PDF page on its "
        "own, so they attribute text by printed page.\n",
        "How this was seen: the same documents were parsed in batches that cut the document at "
        "fixed pages, with no overlap, so a paragraph could not be joined across a cut. "
        f"{differing} of {pages} pages then differed from the whole-document parse, always the two "
        "pages on either side of a cut, and nothing else. The text did not disappear: what the "
        "first page lost, the second gained (characters per page, whole-document parse to cut):\n",
        _table(["document", "pages", "first page", "second page", "characters moved"], rows) + "\n",
        "Effect: evidence at the top of a page that continues a paragraph can be filed under the "
        "page before. Page-level recall is a little lower for Docling, and a citation can point "
        "one page early. It is a property of the whole-document parse, not of batching: batches "
        "that overlap by one page give the same text as the whole-document parse (see the Docling "
        "batches row above).\n",
        "Possible follow-up if Docling wins: split each paragraph across the pages it covers, "
        "using the per-page character spans Docling records, and score that as a row of its own.\n",
    ]
    return lines


def timing_rows(results: dict) -> list[list[str]]:
    """One row per document: seconds per page for each parser, and how busy the computer was with
    other work while Docling, the slowest parser, ran."""
    names = [n for n in RUN_ORDER if n in results["parsers"]]
    rows = []
    for document in results["documents"]:
        entries = {
            n: results["parsers"][n].get("timing_by_document", {}).get(document) for n in names
        }
        pages = next((e["pages"] for e in entries.values() if e), None)
        row = [f"`{document}`", str(pages) if pages is not None else "n/a"]
        for n in names:
            e = entries[n]
            row.append(f"{e['seconds'] / e['pages']:.2f}" if e and e["pages"] else "n/a")
        docling = entries.get("docling")
        if docling and docling.get("other_cpu_mean") is not None:
            flag = is_disturbed(docling["other_cpu_mean"], docling["other_cpu_peak"])
            row.append(
                f"{docling['other_cpu_mean']:.1f} / {docling['other_cpu_peak']:.1f}"
                + (" (disturbed)" if flag else "")
            )
        else:
            row.append("not measured")
        row.append("yes" if docling and docling.get("batch_pages") else "no")
        rows.append(row)
    return rows


STRUCTURE_ARMS = (
    ("pypdf", "pypdf, fixed chunks"),
    ("docling", "Docling, fixed chunks"),
    (STRUCTURE_PARSER, "Docling, structure-aware chunks"),
)


def structure_result_section(results: dict) -> list[str]:
    """The result of the structure-aware test and the verdict of the rule, once it has been run."""
    test = results.get("structure_test")
    if not test:
        return []
    groups = [
        ("All", "all"),
        ("Golden", "golden"),
        ("FinanceBench", "financebench"),
        ("Table questions", "table"),
        ("Text questions", "text"),
    ]
    first = test["arms"]["pypdf"]["retrieval"]
    header = [f"{label} ({first[key]['n']})" for label, key in groups]

    def table(metric: str) -> str:
        rows = [
            [label] + [_n(test["arms"][name]["retrieval"][key][metric]) for _, key in groups]
            for name, label in STRUCTURE_ARMS
        ]
        return _table(["arm"] + header, rows)

    hits = [
        [label]
        + [
            f"{test['arms'][name]['retrieval'][key]['hits']} of "
            f"{test['arms'][name]['retrieval'][key]['n']}"
            for _, key in groups
        ]
        for name, label in STRUCTURE_ARMS
    ]
    paired = [
        [pair.replace(STRUCTURE_PARSER, "structure-aware Docling"), str(c["a_better"]),
         str(c["b_better"]), str(c["same"])]
        for pair, c in test["paired"].items()
    ]  # fmt: skip
    chunks = test["chunks"]
    code = test["code"]
    return [
        "## Result of the structure-aware test\n",
        f"Run once, on {test['created'][:10]}, with the code of commit `{code['commit']}`"
        + (" plus uncommitted changes" if code["uncommitted_changes"] else "")
        + f". Docling's saved parses, cut by `chunk_structured`, against pypdf and Docling with "
        f"fixed chunks, on the same {test['questions']['answerable']} answerable questions. All "
        "three arms were searched with the same question vectors. The chunker was not changed "
        "after seeing any result, and small sections are not merged.\n",
        "recall@5:\n",
        table("recall") + "\n",
        "MRR:\n",
        table("mrr") + "\n",
        "Questions with at least one gold page in the top 5:\n",
        _table(["arm"] + header, hits) + "\n",
        "Question by question, how often the first arm found more of the gold pages than the "
        "second:\n",
        _table(["pair (A vs B)", "A better", "B better", "same"], paired) + "\n",
        f"**Decision rule applied, as written above:** {format_verdict(test['verdict'])}\n",
        f"What was cut: {chunks['chunks']:,} chunks from {chunks['documents']} documents "
        f"({chunks['tokens']:,} tokens; fixed chunks of the same documents are 1,084), "
        f"{chunks['small']} of them under {SMALL_CHUNK_TOKENS} tokens, {chunks['tables']} tables "
        f"({chunks['tables_split']} over the limit and cut between rows, {chunks['rows_split']} "
        f"single rows cut by tokens), and {chunks['missing_characters']} characters of the pages' "
        "text missing from the chunks.\n",
        f"Spend: ${test['spent_usd']:.4f} of embeddings (cap ${test['max_cost_usd']:.2f}).\n",
        "What the test does and does not show: it measures this chunker as built (a new chunk at "
        "every heading, tables kept whole, no merging of small sections), once, on 15 documents "
        "and 81 questions. It does not measure other ways of cutting Docling's text.\n",
    ]


def render_report(results: dict) -> str:
    """The text of eval/bakeoff.md, from a saved run. Facts only: the choice is made elsewhere."""
    parsers = results["parsers"]
    names = [n for n in RUN_ORDER if n in parsers]
    questions = results["questions"]
    groups = [("All", "all"), ("Golden", "golden"), ("FinanceBench", "financebench"),
              ("Table questions", "table"), ("Text questions", "text")]  # fmt: skip
    sizes = parsers[names[0]]["retrieval"]
    header = [f"{label} ({sizes[key]['n']})" for label, key in groups]

    def by_group(metric: str) -> list[list[str]]:
        return [
            [n] + [_n(parsers[n]["retrieval"][key][metric]) for _, key in groups] for n in names
        ]

    hits = [[n] + [f"{parsers[n]['retrieval'][key]['hits']} of {parsers[n]['retrieval'][key]['n']}"
                   for _, key in groups] for n in names]  # fmt: skip
    one_question = 100 / questions["answerable"]
    out: list[str] = []
    add = out.append
    add("# Parser bake-off\n")
    add(
        "Which parser should read the documents? pypdf, PyMuPDF4LLM and Docling each read the same "
        f"{len(results['documents'])} documents. Every parser's pages were cut into the same fixed "
        "800-token chunks (100 overlap), embedded with `text-embedding-3-small`, and searched with "
        "the same questions. Only retrieval is scored: there is no answer model and no judge, so "
        "the parser is the only thing that differs between rows.\n"
    )
    add("## Read this first\n")
    add(
        f"- **Scope.** The scores cover {len(results['documents'])} documents and "
        f"{questions['total']} questions ({questions['answerable']} with a gold page; the "
        f"{questions['total'] - questions['answerable']} unanswerable ones have nothing to "
        "retrieve and are left out). They compare the parsers **with each other only**. They "
        "are not comparable with the 0.503 recall@5 of the naive baseline in `ablation.md`, "
        "which searched "
        "84 filings at once (14,156 chunks); here a FinanceBench question searches only the 12 "
        "filings below."
    )
    add(
        f"- **Noise.** One question moves a score by about {one_question:.1f} points. **Gaps under "
        "about 5 points are within noise**: the question-by-question counts below show how few "
        "questions separate the parsers."
    )
    add(
        "- **Licence.** `pymupdf4llm` and `pymupdf` are AGPL-3.0 (or a paid Artifex licence). They "
        "are installed only in the `bakeoff` dependency group. The app imports neither. Outside "
        "this comparison, one evaluation check imports `pymupdf`: line 3a of row 13 in "
        "`eval/redteam.py`, which uses it as a second reader."
    )
    add(
        f"- **Cost.** ${results['spent_usd']:.4f} of embeddings in all runs together "
        f"(cap ${results['max_cost_usd']:.2f}); no other paid call."
    )
    add(
        "- **Outcome.** Docling was not adopted, with fixed or with structure-aware chunks, and "
        'pypdf is still the parser. Where the text below says "for now", "next" or "possible '
        'follow-up", it was written before that was known, and no follow-up was run.\n'
    )

    add("## Setup\n")
    add(
        _table(
            ["Part", "Value"],
            [
                [
                    "Code",
                    f"commit `{results['code']['commit']}`"
                    + (
                        ", with uncommitted changes"
                        if results["code"]["uncommitted_changes"]
                        else ""
                    ),
                ],
                ["Run date", results["created"][:10]],
                ["Parsers", "; ".join(f"`{parsers[n]['name']}`" for n in names)],
                [
                    "Docling settings",
                    "OCR off, table model in accurate mode, 4 threads (its default), "
                    "CPU only, no tuning",
                ],
                ["Docling batches", docling_batches_text(results)],
                ["Chunking", "fixed 800 tokens, 100 overlap (`cl100k_base`), for every parser"],
                [
                    "Search",
                    f"vector search, exact cosine distance, top {results['top_k']}, one "
                    "workspace per parser and dataset (golden documents apart from filings)",
                ],
                [
                    "Metrics",
                    "recall@5 and MRR as in the main harness (`eval/metrics.py`), over answerable "
                    "questions",
                ],
                [
                    "Table questions",
                    f"{questions['table']} of {questions['answerable']}: golden questions of "
                    "type `table_lookup`, and FinanceBench questions whose evidence page is "
                    f"at least {int(TABLE_NUMERIC_SHARE * 100)}% numbers (FinanceBench's own "
                    "reference text, so no parser decides it). A heuristic, not a label",
                ],
                ["Machine", "Windows 11 laptop, Intel Core i7-1355U (10 cores), 16 GB RAM, no GPU"],
                ["Documents", ", ".join(f"`{d}`" for d in results["documents"])],
            ],
        )
        + "\n"
    )

    add("## Retrieval\n")
    add(
        "recall@5: the share of a question's gold pages found in the top 5 chunks from the right "
        "document, averaged over the questions. The number in brackets is how many "
        "questions are in the group.\n"
    )
    add(_table(["recall@5"] + header, by_group("recall")) + "\n")
    add(
        "MRR: 1 divided by the rank of the first chunk that hits a gold page (0 if none is in the "
        "top 5), averaged.\n"
    )
    add(_table(["MRR"] + header, by_group("mrr")) + "\n")
    add("Questions with at least one gold page in the top 5:\n")
    add(_table(["parser"] + header, hits) + "\n")

    add("### How much of the gap is noise\n")
    add(
        "For each pair, the number of questions on which one parser found more of the gold pages "
        "than the other (recall@5 higher):\n"
    )
    paired = [[pair, str(c["a_better"]), str(c["b_better"]), str(c["same"])]
              for pair, c in results["paired"].items()]  # fmt: skip
    add(_table(["pair (A vs B)", "A better", "B better", "same"], paired) + "\n")

    add("## Speed\n")
    add(
        "Seconds per page on this laptop, one document at a time, one process. Docling's models "
        "were loaded before the first document, so loading is not in its times.\n"
    )
    speed_rows = []
    for n in names:
        t = parsers[n]["timing"]
        total_time = _hours(t["seconds"]) if t["seconds"] >= 3600 else f"{t['seconds']:.0f} s"
        speed_rows.append([
            n, str(t["pages"]), total_time,
            _n(t["overall"], 2), _n(t["mean_of_documents"], 2), _n(t["stdev"], 2),
            f"{_n(t['fastest'], 2)} to {_n(t['slowest'], 2)}",
        ])  # fmt: skip
    add(
        _table(
            [
                "parser",
                "pages",
                "total time",
                "s/page (all pages)",
                "mean of documents",
                "std. deviation",
                "fastest to slowest document",
            ],
            speed_rows,
        )
        + "\n"
    )
    memory = results.get("memory")
    if memory and memory.get("lowest_gb") is not None:
        add(
            f"Memory: {memory['at_start_gb']} GB free at the start, lowest "
            f"{memory['lowest_gb']} GB during the run (it stops below "
            f"{memory['stop_below_gb']} GB).\n"
        )
    disturbed = []
    for n in names:
        t = parsers[n]["timing"]
        disturbed.append([n, f"{t['documents']}", f"{t['disturbed']}", f"{t['unmeasured']}",
                          f"{t['worst_other_cpu']:.1f}"])  # fmt: skip
    add(
        "Was the machine idle? Every parse was watched: each second, the CPU use of everything "
        f"except the parser. A timing counts as disturbed if other programs used more than "
        f"{DISTURBED_MEAN_POINTS:.0f} points of the CPU on average or more than "
        f"{DISTURBED_MAX_POINTS:.0f} at any second.\n"
    )
    add(
        _table(
            ["parser", "timed documents", "disturbed", "not measured", "worst second (points)"],
            disturbed,
        )
        + "\n"
    )
    memory_rows = []
    for n in names:
        t = parsers[n]["timing"]
        memory_rows.append(
            [
                n,
                _n(t.get("process_peak_gb"), 2),
                _n(t.get("lowest_free_gb"), 2),
                f"{t.get('memory_measured', 0)} of {t['documents']}",
            ]
        )
    add(
        "Memory while parsing: the most the parser's process held, and the least memory left "
        "free for other programs (GB). Measured on the documents parsed in the final runs; "
        "documents parsed in earlier runs have no memory record.\n"
    )
    add(
        _table(
            ["parser", "peak of the process (GB)", "lowest free memory (GB)", "documents measured"],
            memory_rows,
        )
        + "\n"
    )
    add(
        "Seconds per page for every document, and for Docling the CPU use of other programs "
        "while it ran (average / highest second, in points of the whole CPU). The last column says "
        "whether Docling read the document in batches of pages.\n"
    )
    add(
        _table(
            ["document", "pages"]
            + [f"{n} s/page" for n in names]
            + ["Docling: other CPU (%)", "Docling in batches"],
            timing_rows(results),
        )
        + "\n"
    )
    add(
        f"Estimate for all 87 documents ({FULL_CORPUS_PAGES:,} pages) at each parser's measured "
        "speed, from the pages-weighted average, with the range from the fastest to the slowest "
        "document:\n"
    )
    est = []
    for n in names:
        t = parsers[n]["timing"]
        if t["overall"] is None:
            continue
        est.append([n, _hours(t["overall"] * FULL_CORPUS_PAGES),
                    f"{_hours(t['fastest'] * FULL_CORPUS_PAGES)} to "
                    f"{_hours(t['slowest'] * FULL_CORPUS_PAGES)}"])  # fmt: skip
    add(_table(["parser", "full parse (estimate)", "range"], est) + "\n")

    add("## Text one parser lacks compared with another\n")
    add(
        "Both directions, over the 15 documents. Words and numbers are compared ignoring order "
        "and layout (`5,363` counts as the words `5` and `363`); a cell is the characters of the "
        "words that the column parser has and the row parser does not, and that as a share of all "
        "the column parser's characters. A parser lacking text is not always worse: it may have "
        "dropped page headers, or the other parser may have repeated text.\n"
    )
    lacks_rows = []
    for a in names:
        row = [f"**{a}** lacks"]
        for b in names:
            if a == b:
                row.append("-")
            else:
                c = results["lacks"][a][b]
                row.append(f"{c['lacks']:,} ({100 * c['lacks'] / c['of']:.1f}%)")
        lacks_rows.append(row)
    add(_table(["row lacks, compared with column"] + names, lacks_rows) + "\n")
    left_out = []
    for a in names:
        for b in names:
            c = results["lacks"][a].get(b)
            if c and c["on_purpose"]:
                left_out.append([a, b, f"{c['on_purpose']:,}", f"{c['lacks'] - c['on_purpose']:,}"])
    if left_out:
        add(
            "Part of Docling's gap is text it **left out on purpose** (page headers and footers, "
            "which it labels). Of each count above:\n"
        )
        add(
            _table(["parser", "compared with", "left out on purpose", "really missing"], left_out)
            + "\n"
        )
    cleaning = [[n, f"{parsers[n]['cleaning']['characters_removed']:,}",
                 str(parsers[n]["cleaning"]["pages_without_text"])] for n in names]  # fmt: skip
    add("What our own cleaning removed (NUL characters) and pages with no text, per parser:\n")
    add(_table(["parser", "characters removed by cleaning", "pages without text"], cleaning) + "\n")

    add("## Page-number check\n")
    add(
        "Each evidence item in the answer keys names a PDF page. The check parses the document and "
        "finds the page whose text matches the evidence best (`eval/bakeoff.py`, `pages`). "
        "*Match*: the right page. *Shifted*: the neighbouring page. *Elsewhere*: another page. "
        "*Not found*: the evidence text is not on any page, which means the parser left it out.\n"
    )
    check = []
    for n in names:
        c = parsers[n]["page_check"]
        check.append([n, f"{c['documents_with_right_page_count']} of {c['documents']}",
                      str(c["evidence"]), str(c["match"]), str(c["shifted"]), str(c["elsewhere"]),
                      str(c["not found"])])  # fmt: skip
    add(
        _table(
            [
                "parser",
                "documents with the PDF's page count",
                "evidence items",
                "match",
                "shifted",
                "elsewhere",
                "not found",
            ],
            check,
        )
        + "\n"
    )
    failed = [(n, f) for n in names for f in parsers[n]["failed"]]
    if failed:
        add(
            "Documents a parser could not read: " + "; ".join(f"{n}: {f}" for n, f in failed) + "\n"
        )

    for line in page_break_section(results):
        add(line)
    add("## Limits\n")
    for line in (
        "The 15 documents were chosen for variety, not at random, so the numbers do not describe "
        "all documents.",
        "Chunks are fixed-size for every parser. Docling's headings and whole tables are not used "
        "here: that is the next row (structure-aware chunks). This table measures only what the "
        "parser's text gives a fixed chunker.",
        "81 questions: a parser that is better on a few questions looks the same as a parser that "
        "is better in general. See the question-by-question counts.",
        "Docling ran with its defaults (accurate tables, 4 threads). A faster setting may change "
        "both its speed and its text. That would be a separate measured row.",
        "Speeds are for one laptop on CPU, one document at a time.",
    ):
        add(f"- {line}")
    for line in decision_rule_section(results):
        add(line)
    for line in structure_result_section(results):
        add(line)
    return "\n".join(out).rstrip("\n") + "\n"  # exactly one newline at the end


def run_report(out_path: Path) -> int:
    try:
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"no results yet: run `run` first ({RESULTS_FILE})")
        return 2
    if STRUCTURE_FILE.exists():
        results["structure_test"] = json.loads(STRUCTURE_FILE.read_text(encoding="utf-8"))
    out_path.write_text(render_report(results), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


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
    plan = commands.add_parser("plan", help="free dry run: documents, questions, time and cost")
    plan.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    run = commands.add_parser("run", help="parse, embed and score all three parsers (costs money)")
    run.add_argument("--yes", action="store_true", help="confirm that this run may spend money")
    run.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    run.add_argument("--reset", action="store_true", help="first delete earlier bake-off chunks")
    run.add_argument(
        "--retime",
        nargs="+",
        choices=sorted(PARSERS),
        default=[],
        help="parse and time these parsers again (only on the first run: it forgets their parses)",
    )
    run.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    report = commands.add_parser("report", help="write the saved results as eval/bakeoff.md")
    report.add_argument("--out", type=Path, default=REPORT_FILE)
    structure = commands.add_parser(
        "structure",
        help="structure-aware Docling against pypdf: a free dry run, or the paid run with --yes",
    )
    structure.add_argument("--yes", action="store_true", help="the paid run (costs money)")
    structure.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    structure.add_argument(
        "--rerun", action="store_true", help="repeat a test that was already run"
    )
    structure.add_argument(
        "--cache-dir", type=Path, default=None, help="default: data/cache/parsed"
    )
    batch = commands.add_parser(
        "batchcheck", help="check that Docling in batches of pages gives the same text"
    )
    batch.add_argument("--cache-dir", type=Path, default=None, help="default: data/cache/parsed")
    commands.add_parser(
        "cleanup", help="delete the bake-off documents and chunks from the database"
    )
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.max_cost_usd <= 0:
            parser.error("--max-cost-usd must be positive")
        if not args.yes:
            print("This would spend money. Run `plan` first, then add --yes to go ahead.")
            return 2
        return run_bakeoff(args.max_cost_usd, args.cache_dir, args.reset, args.retime)
    if args.command == "structure":
        if args.max_cost_usd <= 0:
            parser.error("--max-cost-usd must be positive")
        if not args.yes:
            return run_structure_plan(args.cache_dir)
        return run_structure(args.max_cost_usd, args.cache_dir, args.rerun)
    if args.command == "batchcheck":
        return run_batchcheck(args.cache_dir)
    if args.command == "report":
        return run_report(args.out)
    if args.command == "cleanup":
        return cleanup_bakeoff()
    if args.command == "pages":
        return run_pages(args.parser, args.documents, args.cache_dir)
    if args.command == "plan":
        return run_plan(args.cache_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
