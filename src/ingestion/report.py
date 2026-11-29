"""Dry run of ingestion: ``uv run python -m src.ingestion.report``.

Reads every PDF of both evaluation corpora, chunks it, and counts pages, empty pages, tokens and
chunks, plus the exact cost of embedding all the chunks. Nothing is sent anywhere and nothing is
stored, so it is free. The console shows counts and document names only, never page text.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.ingestion.chunking import EMBEDDING_MODEL, Encoder, TiktokenEncoder, chunk_pages
from src.ingestion.corpus import CORPORA, REPO_ROOT, CorpusDocument, load_corpus
from src.ingestion.pdf_text import ExtractionError, extract_pdf

# Dollars per million tokens for text-embedding-3-small, from OpenAI's pricing page (2026-11-27).
EMBEDDING_PRICE_PER_MILLION = 0.02
SPARSE_CHARS = 50  # a page with fewer non-space characters than this is "sparse"
DEFAULT_OUT = REPO_ROOT / "eval" / "results" / "ingestion_dry_run.json"


@dataclass
class DocStats:
    workspace: str
    document: str
    opened: bool = False
    error: str | None = None  # why the PDF could not be opened, if it could not
    encrypted: bool = False
    pages: int = 0
    empty_pages: list[int] = field(default_factory=list)  # pages with no text at all
    sparse_pages: int = 0  # pages with some text, but under SPARSE_CHARS characters
    page_errors: int = 0  # pages the reader failed on
    text_tokens: int = 0  # tokens of the page text, before chunking
    chunks: int = 0
    chunk_tokens: int = 0  # tokens that will be embedded (chunks overlap, so more than text)
    seconds: float = 0.0


def analyze(doc: CorpusDocument, encoder: Encoder) -> DocStats:
    """Read and chunk one PDF and count what is in it."""
    stats = DocStats(workspace=doc.workspace, document=doc.document)
    started = time.perf_counter()
    try:
        if not doc.path.exists():
            raise ExtractionError("file not found")
        extracted = extract_pdf(doc.path)
    except ExtractionError as exc:
        stats.error = str(exc)
        stats.seconds = time.perf_counter() - started
        return stats

    stats.opened = True
    stats.encrypted = extracted.encrypted
    stats.pages = len(extracted.pages)
    for page in extracted.pages:
        visible = len("".join(page.text.split()))
        if page.error:
            stats.page_errors += 1
        if visible == 0:
            stats.empty_pages.append(page.page)
        else:
            if visible < SPARSE_CHARS:
                stats.sparse_pages += 1
            stats.text_tokens += len(encoder.encode(page.text))

    chunks = chunk_pages([(p.page, p.text) for p in extracted.pages], encoder)
    stats.chunks = len(chunks)
    stats.chunk_tokens = sum(c.token_count for c in chunks)
    stats.seconds = time.perf_counter() - started
    return stats


_worker_encoder: TiktokenEncoder | None = None


def _analyze_in_worker(doc: CorpusDocument) -> DocStats:
    """Runs inside a worker process, which builds its own tokenizer once."""
    global _worker_encoder
    if _worker_encoder is None:
        _worker_encoder = TiktokenEncoder()
    return analyze(doc, _worker_encoder)


def run(
    docs: list[CorpusDocument],
    *,
    workers: int = 1,
    encoder: Encoder | None = None,
    progress: Callable[[int, int, DocStats], None] | None = None,
) -> list[DocStats]:
    """Analyze all documents. ``encoder`` forces in-process work (used by tests)."""
    results: list[DocStats] = []
    if encoder is not None or workers <= 1:
        enc = encoder or TiktokenEncoder()
        for i, doc in enumerate(docs, start=1):
            results.append(analyze(doc, enc))
            if progress:
                progress(i, len(docs), results[-1])
        return results

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_analyze_in_worker, doc) for doc in docs]
        for i, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if progress:
                progress(i, len(docs), results[-1])
    return sorted(results, key=lambda s: (s.workspace, s.document))


def totals(stats: list[DocStats]) -> dict[str, Any]:
    """Add up the counts. The cost is exact for the tokens that will be embedded."""
    chunk_tokens = sum(s.chunk_tokens for s in stats)
    return {
        "documents": len(stats),
        "opened": sum(s.opened for s in stats),
        "pages": sum(s.pages for s in stats),
        "empty_pages": sum(len(s.empty_pages) for s in stats),
        "sparse_pages": sum(s.sparse_pages for s in stats),
        "page_errors": sum(s.page_errors for s in stats),
        "text_tokens": sum(s.text_tokens for s in stats),
        "chunks": sum(s.chunks for s in stats),
        "chunk_tokens": chunk_tokens,
        "embedding_cost_usd": round(chunk_tokens * EMBEDDING_PRICE_PER_MILLION / 1_000_000, 6),
    }


def _row(name: str, t: dict[str, Any]) -> str:
    return (
        f"{name:<18}{t['documents']:>5}{t['pages']:>9,}{t['empty_pages']:>8,}"
        f"{t['text_tokens']:>13,}{t['chunks']:>9,}{t['chunk_tokens']:>13,}"
        f"{'$' + format(t['embedding_cost_usd'], '.4f'):>10}"
    )


def print_report(stats: list[DocStats], encoder_name: str, seconds: float) -> None:
    """Print counts and document names only."""
    print(f"tokenizer: {encoder_name} (for {EMBEDDING_MODEL})")
    print(
        f"{'':<18}{'docs':>5}{'pages':>9}{'empty':>8}{'text tokens':>13}"
        f"{'chunks':>9}{'embed tokens':>13}{'cost':>10}"
    )
    for workspace in CORPORA:
        group = [s for s in stats if s.workspace == workspace]
        if group:
            print(_row(workspace, totals(group)))
    print(_row("TOTAL", totals(stats)))
    print(f"price used: ${EMBEDDING_PRICE_PER_MILLION} per million tokens   time: {seconds:.0f}s")

    failed = [s for s in stats if not s.opened]
    print(f"\ndocuments that could not be opened: {len(failed)}")
    for s in failed:
        print(f"  {s.workspace}/{s.document}: {s.error}")

    encrypted = [s for s in stats if s.encrypted]
    print(f"\nencrypted documents: {len(encrypted)}")
    for s in encrypted:
        print(f"  {s.workspace}/{s.document}: {'opened' if s.opened else 'NOT opened'}")

    with_empty = [s for s in stats if s.empty_pages]
    print(f"\ndocuments with pages that have no extractable text: {len(with_empty)}")
    for s in with_empty:
        shown = ", ".join(str(p) for p in s.empty_pages[:8])
        more = f", ... (+{len(s.empty_pages) - 8})" if len(s.empty_pages) > 8 else ""
        print(
            f"  {s.workspace}/{s.document}: {len(s.empty_pages)} of {s.pages} pages: {shown}{more}"
        )

    sparse = sum(s.sparse_pages for s in stats)
    errors = [s for s in stats if s.page_errors]
    print(f"\nsparse pages (under {SPARSE_CHARS} characters, not empty): {sparse}")
    print(f"documents with pages the reader failed on: {len(errors)}")
    for s in errors:
        print(f"  {s.workspace}/{s.document}: {s.page_errors} pages")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count pages, tokens, chunks and embedding cost.")
    parser.add_argument("--workspace", choices=sorted(CORPORA), action="append")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    docs = load_corpus(args.workspace)
    encoder = TiktokenEncoder()

    def progress(done: int, total: int, s: DocStats) -> None:
        print(
            f"[{done}/{total}] {s.workspace}/{s.document}: {s.pages} pages, {s.seconds:.1f}s",
            flush=True,
        )

    started = time.perf_counter()
    stats = run(docs, workers=args.workers, progress=progress)
    elapsed = time.perf_counter() - started

    print()
    print_report(stats, encoder.name, elapsed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"totals": totals(stats), "documents": [asdict(s) for s in stats]}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\ndetails per document: {args.out}")
    return 0 if all(s.opened for s in stats) else 1


if __name__ == "__main__":
    sys.exit(main())
