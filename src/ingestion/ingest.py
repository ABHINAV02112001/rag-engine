"""Embed and store the evaluation documents: ``uv run python -m src.ingestion.ingest``.

For each file: pick the reader and the way of cutting it from its extension (src/ingestion/
formats.py: PDF, Markdown, plain text, HTML, DOCX), parse it, clean and check the text
(src/ingestion/parsers.py: scanned PDFs are rejected, what cleaning removed is counted), chunk
it, embed the chunks with OpenAI, and store the document and its chunks in Postgres in ONE
transaction (so a document is either fully stored or not at all). The file's format and, for
formats without pages, the headings above each chunk are stored with it, so they can be cited.

Safety:
  * ``--dry-run`` reads, chunks and counts everything but embeds and stores nothing: it is free.
  * A real run refuses to start without ``--yes``.
  * Documents already stored (same name, same file hash, vectors from this model) are skipped,
    so rerunning never pays twice. A stored document whose file changed is reported, not touched.
  * ``--max-cost-usd`` stops the run before spending past the cap. Finished documents stay stored.
  * Vectors already paid for are reused (the embedding cache, src/ingestion/cache.py): only
    chunks never embedded before, for this workspace and model, are sent to OpenAI. A dry run
    reads the cache too, so its estimate is what a real run would spend.

The console shows counts and document names only: never document text, and never a key.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

from sqlalchemy import func, insert, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from src.common.config import get_settings
from src.common.db import make_engine, make_session_factory
from src.common.interfaces import Parser
from src.common.models import Chunk, Document
from src.ingestion.cache import EmbeddingCache, embed_with_cache, file_sha256
from src.ingestion.chunking import (
    EMBEDDING_MODEL,
    Chunker,
    Encoder,
    TiktokenEncoder,
    chunk_pages,
)
from src.ingestion.chunking import Chunk as TextChunk
from src.ingestion.corpus import CORPORA, CorpusDocument, load_corpus
from src.ingestion.embedder import (
    EMBEDDING_PRICE_PER_MILLION,
    Embedder,
    EmbeddingError,
    OpenAIEmbedder,
    cost_usd,
    embed_texts,
)
from src.ingestion.formats import reader_for
from src.ingestion.parsers import (
    CLEANING_FLAG_SHARE,
    ScannedPdfError,
    TextReport,
    read_document,
)
from src.ingestion.pdf_text import ExtractionError, PypdfParser

PARSER = PypdfParser.name  # the default parser
DEFAULT_MAX_COST_USD = 0.40  # the full run is estimated at about $0.23


class BudgetExceeded(Exception):
    """The next request would take the run past --max-cost-usd."""


# --- reading and chunking one document (CPU only, no network) --------------------------------


@dataclass
class PreparedDocument:
    workspace: str
    name: str
    sha256: str
    page_count: int
    parser: str
    chunks: list[TextChunk] = field(default_factory=list)
    error: str | None = None
    report: TextReport | None = None  # counts from the parser and the cleaning
    source_format: str = "pdf"  # what kind of file it is (documents.source_format)

    @property
    def estimated_tokens(self) -> int:
        return sum(c.token_count for c in self.chunks)


def storable_problem(text: str) -> str | None:
    """Why this text cannot be saved in the database, or None if it can.

    Postgres text columns refuse the NUL character (0x00), and the database driver cannot send
    text that is not valid Unicode. Checking before embedding means we never pay to embed a
    chunk we then cannot store.
    """
    if "\x00" in text:
        return "NUL character"
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return "character that cannot be encoded"
    return None


def prepare_document(
    doc: CorpusDocument,
    encoder: Encoder,
    parser: Parser | None = None,
    chunker: Chunker | None = None,
) -> PreparedDocument:
    """Read, check and chunk one file. Problems are returned in ``error``, not raised.

    The file's extension picks the reader and the way of cutting it (``reader_for``). A parser or
    chunker passed in wins over that choice. A file type that is not supported has no reader and
    comes back with an error, before anything is read.
    """
    reader, unsupported = None, None
    try:
        reader = reader_for(doc.path)
    except ExtractionError as exc:
        unsupported = str(exc)
    parser = parser or (reader.parser if reader else None)
    prepared = PreparedDocument(
        workspace=doc.workspace,
        name=doc.document,
        sha256="",
        page_count=0,
        parser=parser.name if parser else "",
        source_format=reader.source_format if reader else "pdf",
    )
    if parser is None:
        prepared.error = unsupported
        return prepared
    try:
        prepared.sha256 = file_sha256(doc.path)
        read = read_document(parser, doc.path)
    except FileNotFoundError:
        prepared.error = "file not found"
        return prepared
    except (ExtractionError, ScannedPdfError) as exc:
        prepared.error = str(exc)
        return prepared
    prepared.report = read.report
    prepared.page_count = read.report.page_count
    # The way of cutting that suits the file type: fixed-size chunks for PDFs and plain text, along
    # the headings for Markdown, HTML and DOCX (unless the caller gave another one).
    cut = chunker or (reader.chunker if reader else chunk_pages)
    prepared.chunks = cut([(p.page, p.text) for p in read.pages], encoder)
    if not prepared.chunks:
        prepared.error = "no extractable text"
    else:
        unstorable = sum(storable_problem(c.text) is not None for c in prepared.chunks)
        if unstorable:
            prepared.error = (
                f"{unstorable} of {len(prepared.chunks)} chunks cannot be stored "
                "(NUL or unencodable characters)"
            )
    return prepared


_worker_encoder: TiktokenEncoder | None = None


def _prepare_in_worker(
    doc: CorpusDocument, parser: Parser | None, chunker: Chunker | None
) -> PreparedDocument:
    global _worker_encoder
    if _worker_encoder is None:
        _worker_encoder = TiktokenEncoder()
    return prepare_document(doc, _worker_encoder, parser, chunker)


def prepared_documents(
    docs: list[CorpusDocument],
    *,
    workers: int,
    encoder: Encoder | None,
    parser: Parser | None = None,
    chunker: Chunker | None = None,
) -> Iterator[PreparedDocument]:
    """Prepare documents one after another, or several at once in worker processes.

    With no parser given, each file gets the reader for its type (see ``prepare_document``)."""
    if encoder is not None or workers <= 1:
        enc = encoder or TiktokenEncoder()
        for doc in docs:
            yield prepare_document(doc, enc, parser, chunker)
        return
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(_prepare_in_worker, doc, parser, chunker) for doc in docs]
        for future in as_completed(futures):
            yield future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # on an early stop, drop queued work


# --- what is already stored ------------------------------------------------------------------


@dataclass(frozen=True)
class Planned:
    doc: CorpusDocument
    state: str  # pending | stored | changed | missing


def plan_documents(
    docs: list[CorpusDocument], session_factory: sessionmaker[Session], model: str
) -> list[Planned]:
    """Decide for each document: embed it, or skip it because it is already stored."""
    planned = []
    with session_factory() as session:
        for doc in docs:
            if not doc.path.exists():
                planned.append(Planned(doc, "missing"))
                continue
            sha = file_sha256(doc.path)
            existing = session.scalar(
                select(Document).where(
                    Document.workspace_id == doc.workspace, Document.name == doc.document
                )
            )
            if existing is None:
                state = "pending"
            elif existing.file_sha256 != sha:
                state = "changed"  # same name, different file: never overwrite silently
            else:
                stored = session.scalar(
                    select(func.count())
                    .select_from(Chunk)
                    .where(Chunk.document_id == existing.id, Chunk.embedding_model == model)
                )
                state = "stored" if stored else "pending"
            planned.append(Planned(doc, state))
    return planned


def store_document(
    session_factory: sessionmaker[Session],
    prepared: PreparedDocument,
    vectors: list[list[float]],
    model: str,
) -> None:
    """Save a document and all its chunks in one transaction: all or nothing."""
    with session_factory() as session, session.begin():
        document = session.scalar(
            select(Document).where(
                Document.workspace_id == prepared.workspace, Document.name == prepared.name
            )
        )
        if document is None:
            report = prepared.report
            document = Document(
                workspace_id=prepared.workspace,
                name=prepared.name,
                file_sha256=prepared.sha256,
                page_count=prepared.page_count,
                parser=prepared.parser,
                characters_parsed=report.characters_parsed if report else None,
                characters_removed=report.characters_removed if report else None,
                pages_without_text=report.pages_without_text if report else None,
                source_format=prepared.source_format,
            )
            session.add(document)
            session.flush()
        session.execute(
            insert(Chunk),
            [
                {
                    "workspace_id": prepared.workspace,
                    "document_id": document.id,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    "pages": list(chunk.pages),
                    # The headings above the chunk. NULL, not an empty list, when there are none
                    # (every PDF chunk): "no section" is stored one way only.
                    "section": list(chunk.section) or None,
                    "embedding": vector,
                    "embedding_model": model,
                }
                for chunk, vector in zip(prepared.chunks, vectors, strict=True)
            ],
        )


# --- the run ---------------------------------------------------------------------------------


@dataclass
class WorkspaceSummary:
    workspace: str
    documents: int = 0
    already_stored: int = 0
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (document, reason)
    flagged: list[tuple[str, str]] = field(default_factory=list)  # (document, counts): stored
    to_embed: int = 0  # documents read successfully and not yet stored
    stored_now: int = 0
    chunks: int = 0  # chunks of the documents to embed
    estimated_tokens: int = 0  # tokens counted by our tokenizer
    billed_tokens: int = 0  # tokens OpenAI says it charged for (real runs only)
    wasted_tokens: int = 0  # part of billed_tokens that bought nothing we could store
    reused_chunks: int = 0  # chunks that needed no request (cached, or a repeat)
    saved_tokens: int = 0  # the token counts of those chunks
    cache_write_failures: int = 0  # requests whose vectors could not be saved to the cache

    @property
    def tokens_to_send(self) -> int:
        """Estimated tokens that still have to be sent to OpenAI after the cache."""
        return self.estimated_tokens - self.saved_tokens


def dollars(amount: float) -> str:
    """Money for display: at least 2 decimals, up to 4, so a $0.001 cap does not read $0.00."""
    for places in (4, 8):  # 8 only when 4 decimals would change the value (e.g. $0.00005)
        text = f"{amount:.{places}f}".rstrip("0")
        if float(text) == amount:
            break
    if amount != 0 and float(text) == 0:
        return f"${amount:g}"  # too small even for 8 decimals: never show it as zero
    whole, _, decimals = text.partition(".")
    return f"${whole}.{decimals.ljust(2, '0')}"


@dataclass
class IngestResult:
    workspaces: dict[str, WorkspaceSummary]
    stopped_because: str | None = None
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.stopped_because is None and not any(
            s.failed or s.missing for s in self.workspaces.values()
        )


def ingest(
    docs: list[CorpusDocument],
    *,
    session_factory: sessionmaker[Session],
    embedder: Embedder | None,
    dry_run: bool,
    workers: int = 1,
    encoder: Encoder | None = None,
    parser: Parser | None = None,
    chunker: Chunker | None = None,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    limit_docs: int | None = None,
    model: str = EMBEDDING_MODEL,
    progress: Callable[[str], None] | None = None,
    embedding_cache: EmbeddingCache | None = None,
) -> IngestResult:
    """Embed and store the documents (or, with dry_run, only count what that would take)."""
    if not dry_run and embedder is None:
        raise ValueError("an embedder is required for a real run")
    started = time.perf_counter()
    summaries = {w: WorkspaceSummary(w) for w in dict.fromkeys(d.workspace for d in docs)}
    say = progress or (lambda message: None)
    vector_cache = embedding_cache or EmbeddingCache(session_factory)

    pending: list[CorpusDocument] = []
    for planned in plan_documents(docs, session_factory, model):
        summary = summaries[planned.doc.workspace]
        summary.documents += 1
        if planned.state == "stored":
            summary.already_stored += 1
        elif planned.state == "changed":
            summary.changed.append(planned.doc.document)
        elif planned.state == "missing":
            summary.missing.append(planned.doc.document)
        else:
            pending.append(planned.doc)
    if limit_docs is not None:
        pending = pending[:limit_docs]
    already = sum(s.already_stored for s in summaries.values())
    say(f"{len(pending)} documents to process, {already} already stored")

    result = IngestResult(workspaces=summaries)
    billed_total = 0

    def pay(summary: WorkspaceSummary, tokens: int, *, wasted: bool = False) -> None:
        """Count money as spent the moment OpenAI has charged for it."""
        nonlocal billed_total
        billed_total += tokens
        summary.billed_tokens += tokens
        if wasted:
            summary.wasted_tokens += tokens

    for done, prepared in enumerate(
        prepared_documents(
            pending, workers=workers, encoder=encoder, parser=parser, chunker=chunker
        ),
        start=1,
    ):
        summary = summaries[prepared.workspace]
        if prepared.error:
            summary.failed.append((prepared.name, prepared.error))
            label = f"{prepared.workspace}/{prepared.name}"
            say(f"[{done}/{len(pending)}] {label}: FAILED ({prepared.error})")
            continue
        summary.to_embed += 1
        summary.chunks += len(prepared.chunks)
        summary.estimated_tokens += prepared.estimated_tokens
        if prepared.report is not None and prepared.report.flagged:
            summary.flagged.append((prepared.name, prepared.report.describe()))
        if dry_run:
            plan = vector_cache.plan(
                prepared.workspace,
                model,
                [c.text for c in prepared.chunks],
                [c.token_count for c in prepared.chunks],
            )
            summary.reused_chunks += plan.reused_chunks
            summary.saved_tokens += plan.saved_tokens
            say(
                f"[{done}/{len(pending)}] {prepared.workspace}/{prepared.name}: "
                f"{len(prepared.chunks)} chunks, {prepared.estimated_tokens:,} tokens"
                f"{reuse_note(plan.reused_chunks, plan.saved_tokens)}"
                f"{text_notes(prepared.report)}"
            )
            continue

        def guard(tokens_in_this_document: int, spent: int = billed_total) -> None:
            if cost_usd(spent + tokens_in_this_document) > max_cost_usd:
                raise BudgetExceeded

        label = f"{prepared.workspace}/{prepared.name}"
        try:
            embedded = embed_with_cache(
                embedder,  # type: ignore[arg-type]  # checked above: real runs have an embedder
                vector_cache,
                prepared.workspace,
                model,
                [c.text for c in prepared.chunks],
                [c.token_count for c in prepared.chunks],
                before_request=guard,
                embed=embed_texts,
            )
        except (BudgetExceeded, EmbeddingError) as exc:
            # Requests that succeeded before the failure were still charged for.
            pay(summary, getattr(exc, "billed_tokens", 0), wasted=True)
            if isinstance(exc, BudgetExceeded):
                result.stopped_because = (
                    f"the next request would pass the {dollars(max_cost_usd)} cost cap"
                )
            else:
                result.stopped_because = str(exc)
            break
        except Exception as exc:  # anything else: this document fails, the run carries on
            pay(summary, getattr(exc, "billed_tokens", 0), wasted=True)
            summary.failed.append((prepared.name, f"could not embed: {type(exc).__name__}"))
            continue

        # The money is spent the moment the embedding comes back, whatever happens next.
        pay(summary, embedded.billed_tokens)
        summary.reused_chunks += embedded.reused_chunks
        summary.saved_tokens += embedded.saved_tokens
        summary.cache_write_failures += embedded.cache_write_failures
        try:
            store_document(session_factory, prepared, embedded.vectors, model)
        except Exception as exc:  # report the type only and carry on
            summary.wasted_tokens += embedded.billed_tokens
            summary.failed.append(
                (prepared.name, f"embedded but not stored ({type(exc).__name__}); cost counted")
            )
            say(
                f"[{done}/{len(pending)}] {label}: embedded but NOT stored "
                f"({type(exc).__name__}), {embedded.billed_tokens:,} tokens billed "
                f"(total ${cost_usd(billed_total):.4f})"
            )
            continue
        summary.stored_now += 1
        say(
            f"[{done}/{len(pending)}] {label}: stored {len(prepared.chunks)} chunks, "
            f"{embedded.billed_tokens:,} tokens billed (total ${cost_usd(billed_total):.4f})"
            f"{reuse_note(embedded.reused_chunks, embedded.saved_tokens)}"
            f"{cache_write_note(embedded.cache_write_failures)}"
            f"{text_notes(prepared.report)}"
        )
    result.seconds = time.perf_counter() - started
    return result


# --- printing --------------------------------------------------------------------------------


def reuse_note(reused_chunks: int, saved_tokens: int) -> str:
    if not reused_chunks:
        return ""
    return f"; {reused_chunks} chunks reused from the cache ({saved_tokens:,} tokens)"


def cache_write_note(failures: int) -> str:
    if not failures:
        return ""
    return f"; WARNING: {failures} requests could not be saved to the cache"


def text_notes(report: TextReport | None) -> str:
    """Extra counts for a progress line, only when there is something to say."""
    if report is None:
        return ""
    notes = []
    if report.pages_without_text:
        notes.append(f"{report.pages_without_text} pages without text")
    if report.characters_removed:
        notes.append(report.describe())
    return "".join(f"; {note}" for note in notes)


def _total(result: IngestResult) -> WorkspaceSummary:
    total = WorkspaceSummary("TOTAL")
    for s in result.workspaces.values():
        total.documents += s.documents
        total.already_stored += s.already_stored
        total.changed += s.changed
        total.missing += s.missing
        total.failed += s.failed
        total.flagged += s.flagged
        total.to_embed += s.to_embed
        total.stored_now += s.stored_now
        total.chunks += s.chunks
        total.estimated_tokens += s.estimated_tokens
        total.billed_tokens += s.billed_tokens
        total.wasted_tokens += s.wasted_tokens
        total.reused_chunks += s.reused_chunks
        total.saved_tokens += s.saved_tokens
        total.cache_write_failures += s.cache_write_failures
    return total


def print_result(result: IngestResult, *, dry_run: bool, max_cost_usd: float) -> None:
    """Counts and document names only."""
    print(
        f"{'':<19}{'docs':>5}{'stored':>8}{'changed':>9}{'failed':>8}"
        f"{'to embed':>10}{'chunks':>9}{'est. tokens':>13}{'est. cost':>11}"
    )
    rows = [*result.workspaces.values(), _total(result)]
    for s in rows:
        print(
            f"{s.workspace:<19}{s.documents:>5}{s.already_stored:>8}{len(s.changed):>9}"
            f"{len(s.failed) + len(s.missing):>8}{s.to_embed:>10}{s.chunks:>9,}"
            f"{s.estimated_tokens:>13,}{'$' + format(cost_usd(s.tokens_to_send), '.4f'):>11}"
        )
    print(
        f"price: ${EMBEDDING_PRICE_PER_MILLION} per million tokens   "
        f"cost cap: {dollars(max_cost_usd)}   (est. cost = what is still to be sent)"
    )
    cached = _total(result)
    print(
        f"embedding cache: {cached.reused_chunks:,} of {cached.chunks:,} chunks reused, "
        f"{cached.chunks - cached.reused_chunks:,} to send"
    )
    print(
        f"tokens saved by the cache: {cached.saved_tokens:,} "
        f"(${cost_usd(cached.saved_tokens):.4f}); still to send: {cached.tokens_to_send:,} "
        f"tokens (${cost_usd(cached.tokens_to_send):.4f})"
    )
    if cached.cache_write_failures:
        print(f"WARNING: {cached.cache_write_failures} requests could not be saved to the cache")
    if not dry_run:
        total = _total(result)
        print(
            f"stored now: {total.stored_now} documents   billed tokens: {total.billed_tokens:,}   "
            f"actual cost: ${cost_usd(total.billed_tokens):.4f}   time: {result.seconds:.0f}s"
        )
        if total.wasted_tokens:
            print(
                f"of which wasted (paid for, but nothing stored): {total.wasted_tokens:,} tokens, "
                f"${cost_usd(total.wasted_tokens):.4f}"
            )
    for s in result.workspaces.values():
        for name in s.changed:
            print(
                "changed on disk since it was stored (skipped, delete it first): "
                f"{s.workspace}/{name}"
            )
        for name in s.missing:
            print(f"PDF not found: {s.workspace}/{name}")
        for name, reason in s.failed:
            print(f"failed: {s.workspace}/{name}: {reason}")
        for name, counts in s.flagged:
            print(
                f"flagged (stored, but check it): {s.workspace}/{name}: {counts}, "
                f"above the {100 * CLEANING_FLAG_SHARE:.2f}% limit"
            )
    if result.stopped_because:
        print(
            f"STOPPED: {result.stopped_because}. Finished documents are stored; rerun to continue."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed the evaluation documents and store them.")
    parser.add_argument("--workspace", choices=sorted(CORPORA), action="append")
    parser.add_argument(
        "--dry-run", action="store_true", help="count only: embed and store nothing"
    )
    parser.add_argument("--yes", action="store_true", help="confirm that this run may spend money")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--limit-docs", type=int, default=None, help="process at most N documents")
    args = parser.parse_args(argv)
    if args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")

    if not args.dry_run and not args.yes:
        print("This would spend money. Run with --dry-run first, then add --yes to go ahead.")
        return 2

    engine = make_engine()
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        print(
            f"cannot reach the database: {type(exc).__name__} (is it running? docker compose up -d)"
        )
        return 2
    schema = inspect(engine)
    if not schema.has_table("embedding_cache"):
        print("the embedding cache table is missing: run  uv run alembic upgrade head  first")
        return 2
    if "source_format" not in {c["name"] for c in schema.get_columns("documents")}:
        print("the database has no file format column yet: run  uv run alembic upgrade head")
        return 2

    embedder: Embedder | None = None
    if not args.dry_run:
        key = get_settings().openai_api_key
        if key is None:
            print("OPENAI_API_KEY is not set in .env")
            return 2
        embedder = OpenAIEmbedder(key)

    mode = (
        "DRY RUN: nothing is embedded, nothing is stored, nothing is spent"
        if args.dry_run
        else "REAL RUN"
    )
    print(f"{mode}\nembedding model: {EMBEDDING_MODEL}")
    result = ingest(
        load_corpus(args.workspace),
        session_factory=make_session_factory(engine),
        embedder=embedder,
        dry_run=args.dry_run,
        workers=args.workers,
        max_cost_usd=args.max_cost_usd,
        limit_docs=args.limit_docs,
        progress=lambda message: print(message, flush=True),
    )
    print()
    print_result(result, dry_run=args.dry_run, max_cost_usd=args.max_cost_usd)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
