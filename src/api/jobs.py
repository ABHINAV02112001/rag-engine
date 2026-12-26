"""The web app's upload job: check a file, read it, embed it page batch by page batch, store it.

The order, fixed in eval/notes/web-app.md ("The web app: decisions and fixed settings"):

1. **The upload is saved under a generated name** in a temporary folder, never under the name
   the visitor gave, and refused at once if it is empty, over the size limit, or of a type that
   is not accepted. The visitor's file name is kept as display text only.
2. **The real type is checked by content, not by extension:** a PDF must start with the PDF
   marker, a Word file must be a zip holding ``word/document.xml``, a text, Markdown, HTML or
   CSV file must decode as text, and a CSV must also parse as CSV. A file whose name and content
   disagree is refused.
3. **The limits come before any embedding:** at most 200 pages for a PDF (counted before the
   text is read) and at most 400,000 tokens for any file (counted from its chunks).
4. **The file is read and cut** by the existing ``prepare_document``, which also runs the
   ingestion scan (hidden text removed, invisible characters stripped).
5. **The session's quotas and the global caps come next,** still before anything is embedded:
   the file's PDF pages and tokens are counted against the session (src/api/sessions.py), and
   every embedding request first reserves its worst case against the daily and total caps. A
   request the caps refuse is never sent. After it, the reservation is replaced by the cost
   the reply reports, or kept as spent if the request failed. If the file is not stored in the
   end, its pages and tokens are given back to the session; the money spent is not.
6. **Chunks are embedded in batches of about 10 pages,** and the pages done are recorded after
   each batch, so the UI can show progress. Vectors already paid for come from the embedding
   cache. The embedder makes no retries: a failure ends the job with a plain reason.
7. **The document is stored in one transaction at the end** (``store_document``), so a job that
   fails partway leaves nothing stored. Vectors bought before the failure stay in the cache.
8. **The temporary file is deleted** whether the job succeeded or failed. If the process is
   stopped before that, the next start-up deletes it (``delete_leftover_uploads``).

The sample document is stored by the same steps, run once by hand as the database owner:
``uv run python -m src.api.jobs ingest-sample --dry-run``, then with ``--yes`` (cap $0.01).

Every database statement here runs under the session factory it is given; the web app gives it
the web app's own login (role rag_web). Nothing here prints or logs a file name or file text: a
failure is logged as its error type only.
"""

import logging
import re
import unicodedata
import uuid
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from pypdf import PdfReader
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from src.api import sessions as web_sessions
from src.api.sessions import LimitReached
from src.common.db import scope_to_workspace
from src.common.models import Document, IngestJob, WebSpend
from src.ingestion.cache import EmbeddingCache, embed_with_cache
from src.ingestion.chunking import EMBEDDING_MODEL, Encoder, TiktokenEncoder
from src.ingestion.chunking import Chunk as TextChunk
from src.ingestion.corpus import CorpusDocument
from src.ingestion.embedder import Embedder, EmbeddingError, EmbeddingResult, embed_texts
from src.ingestion.formats import MAX_FILE_BYTES, csv_rows, decode_text, read_limited
from src.ingestion.ingest import prepare_document, store_document
from src.ingestion.pdf_text import ExtractionError

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = MAX_FILE_BYTES  # the readers' own limit, 20 MB
MAX_PDF_PAGES = 200
MAX_FILE_TOKENS = 400_000
PAGES_PER_BATCH = 10
MAX_NAME_CHARACTERS = 255  # as long as a file's name can be, so no real name is ever cut
WRITE_BLOCK_BYTES = 1024 * 1024
PDF_MARKER_WITHIN = 1024  # the PDF marker may follow a little junk, as readers allow

# Accepted extensions, the format each one names, and the extension the saved copy gets.
UPLOAD_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".csv": "csv",
}
SAVED_SUFFIX = {
    "pdf": ".pdf",
    "docx": ".docx",
    "text": ".txt",
    "markdown": ".md",
    "html": ".html",
    "csv": ".csv",
}
LABEL = {
    "pdf": "a PDF",
    "docx": "a Word file",
    "text": "a text file",
    "markdown": "a Markdown file",
    "html": "an HTML file",
    "csv": "a CSV file",
}

ACCEPTED = (
    "Accepted file types: PDF, Word (.docx), plain text (.txt), Markdown (.md), HTML and CSV."
)
EMBEDDING_FAILED = (
    "The file could not be processed this time. Nothing was retried. You can upload it again."
)
UNEXPECTED = "The file could not be processed."


class UploadRefused(Exception):
    """The upload breaks a rule. The message is plain words for the visitor and holds no text
    from the file and not its name."""


@dataclass(frozen=True)
class SavedUpload:
    path: Path  # the generated name in the temporary folder
    name: str  # the visitor's file name, cleaned: display text only, never a path
    declared_format: str  # the format its extension names


def without_folders(raw: str | None) -> str:
    return (raw or "").replace("\\", "/").rsplit("/", 1)[-1]


def display_name(raw: str | None) -> str:
    """The visitor's file name as display text: no folders, no control characters, and at most
    255 characters. A longer one, which no real file has, is cut before its extension."""
    name = without_folders(raw)
    name = "".join(" " if unicodedata.category(c).startswith("C") else c for c in name)
    name = " ".join(name.split())
    if len(name) > MAX_NAME_CHARACTERS:
        ending = PurePosixPath(name).suffix
        ending = ending if ending.lower() in UPLOAD_FORMATS else ""
        name = name[: MAX_NAME_CHARACTERS - len(ending)].strip() + ending
    return name or "upload"


def declared_format(raw: str | None) -> str:
    """The format the file's extension names. Raises UploadRefused for any other extension. Give
    it the name as it was sent, never ``display_name``'s: a cut or cleaned name can end
    differently."""
    fmt = UPLOAD_FORMATS.get(PurePosixPath(without_folders(raw)).suffix.lower())
    if fmt is None:
        raise UploadRefused(f"This file type is not accepted. {ACCEPTED}")
    return fmt


def save_upload(stream: BinaryIO, raw_name: str | None, folder: Path) -> SavedUpload:
    """Copy an upload into ``folder`` under a generated name, refusing it if it is of a type not
    accepted, empty or over the size limit (nothing is kept then)."""
    fmt = declared_format(raw_name)
    name = display_name(raw_name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}{SAVED_SUFFIX[fmt]}"
    size = 0
    try:
        with path.open("xb") as out:
            while block := stream.read(WRITE_BLOCK_BYTES):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise UploadRefused(
                        f"The file is too large. The limit is {MAX_UPLOAD_BYTES // 2**20} MB."
                    )
                out.write(block)
        if size == 0:
            raise UploadRefused("The file is empty.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return SavedUpload(path=path, name=name, declared_format=fmt)


SAVED_NAME = re.compile(rf"[0-9a-f]{{32}}({'|'.join(map(re.escape, SAVED_SUFFIX.values()))})")


def delete_leftover_uploads(folder: Path) -> int:
    """Delete the uploads a stopped process left in ``folder``; returns how many. Run at start-up,
    when no job can be running. Only names ``save_upload`` makes are touched."""
    deleted = 0
    for path in folder.iterdir() if folder.is_dir() else ():
        if not SAVED_NAME.fullmatch(path.name):
            continue
        try:
            path.unlink()
            deleted += 1
        except OSError as exc:  # the next start tries again
            log.error("a leftover upload could not be deleted (%s)", type(exc).__name__)
    return deleted


def content_format(path: Path) -> str:
    """What the file's bytes are: "pdf", "docx", "text", or "other"."""
    with path.open("rb") as f:
        head = f.read(PDF_MARKER_WITHIN)
    if not head:
        raise UploadRefused("The file is empty.")
    if b"%PDF-" in head:
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as archive:
                return "docx" if "word/document.xml" in archive.namelist() else "other"
        except zipfile.BadZipFile:
            return "other"
    try:
        decode_text(read_limited(path))
    except ExtractionError:
        return "other"
    return "text"


def check_real_type(upload: SavedUpload) -> None:
    """Refuse a file whose content is not the type its name says."""
    actual = content_format(upload.path)
    textual = upload.declared_format in ("text", "markdown", "html", "csv")
    expected = "text" if textual else upload.declared_format
    if actual == expected and upload.declared_format == "csv":
        try:  # a CSV must also parse as one
            csv_rows(decode_text(read_limited(upload.path)))
        except ExtractionError:
            actual = "other"
    if actual != expected:
        raise UploadRefused(
            f"The file's content does not match its name: it is named as "
            f"{LABEL[upload.declared_format]}, but it is not one."
        )


def count_pdf_pages(path: Path) -> int:
    """The number of pages, read from the PDF's page list without reading any text."""
    try:
        return len(PdfReader(path, strict=False).pages)
    except Exception:  # noqa: BLE001 - a damaged or locked PDF; the reason is not shown
        raise UploadRefused("The PDF could not be opened.") from None


def page_batches(
    chunks: Sequence[TextChunk], page_count: int, size: int = PAGES_PER_BATCH
) -> list[tuple[int, list[int]]]:
    """Group chunk positions by the batch of ``size`` pages their first page falls in, in order.
    Each group comes with the number of pages done once it is embedded."""
    groups: dict[int, list[int]] = {}
    for position, chunk in enumerate(chunks):
        groups.setdefault((min(chunk.pages) - 1) // size, []).append(position)
    return [
        (min((group + 1) * size, page_count), positions)
        for group, positions in sorted(groups.items())
    ]


def plain_reason(error: str) -> str:
    """A reader's error as a sentence for the visitor. The readers' messages hold no file text."""
    text = error.strip().rstrip(".")
    return (text[:1].upper() + text[1:] + ".") if text else UNEXPECTED


# --- the job's row -------------------------------------------------------------------------------


def create_job(session_factory: sessionmaker[Session], workspace: str, name: str) -> int:
    with session_factory() as session, session.begin():
        job = IngestJob(workspace_id=workspace, file_name=name)
        session.add(job)
        session.flush()
        return job.id


def _update_job(session_factory: sessionmaker[Session], job_id: int, **values) -> None:
    with session_factory() as session, session.begin():
        session.execute(update(IngestJob).where(IngestJob.id == job_id).values(**values))


def _finish(
    session_factory: sessionmaker[Session], job_id: int, status: str, error: str | None = None
) -> None:
    values: dict[str, object] = {"status": status, "error": error, "finished_at": func.now()}
    if status == "done":
        values["pages_done"] = IngestJob.pages_total
    _update_job(session_factory, job_id, **values)


def _already_stored(session_factory: sessionmaker[Session], workspace: str, name: str) -> bool:
    with session_factory() as session, session.begin():
        scope_to_workspace(session, workspace)
        return (
            session.scalar(
                select(func.count())
                .select_from(Document)
                .where(Document.workspace_id == workspace, Document.name == name)
            )
            > 0
        )


# --- the job -------------------------------------------------------------------------------------


def capped_embed(session_factory: sessionmaker[Session], workspace: str):
    """``embed_texts`` with the global caps around each request: reserve the worst case first
    (a refusal means the request is never sent), then settle the reservation with the tokens
    the reply was billed for, or keep it as spent if the request failed."""

    def embed(embedder, texts, token_counts, *, before_request=None) -> EmbeddingResult:
        worst = web_sessions.embedding_worst_case(sum(token_counts))
        reservation = web_sessions.reserve(
            session_factory, workspace, "embedding", worst, web_sessions.utc_now()
        )
        try:
            result = embed_texts(embedder, texts, token_counts, before_request=before_request)
        except BaseException:
            web_sessions.keep_as_spent(session_factory, reservation, web_sessions.utc_now())
            raise
        cost = web_sessions.embedding_worst_case(result.billed_tokens)
        web_sessions.settle(session_factory, reservation, cost, web_sessions.utc_now())
        return result

    return embed


def run_job(
    job_id: int,
    upload: SavedUpload,
    workspace: str,
    *,
    session_factory: sessionmaker[Session],
    embedder: Embedder,
    encoder: Encoder | None = None,
    model: str = EMBEDDING_MODEL,
) -> None:
    """Check, read, embed and store one upload, recording its status in ``ingest_jobs``. Never
    raises: every failure ends the job as "failed" with a plain reason."""
    claimed: tuple[int, int] | None = None  # (PDF pages, tokens) counted against the session
    stored = False
    try:
        _update_job(session_factory, job_id, status="running")
        check_real_type(upload)
        pdf_pages = 0
        if upload.declared_format == "pdf":
            pages = pdf_pages = count_pdf_pages(upload.path)
            if pages > MAX_PDF_PAGES:
                raise UploadRefused(
                    f"The PDF has {pages} pages. The limit is {MAX_PDF_PAGES} pages a file."
                )
        if _already_stored(session_factory, workspace, upload.name):
            raise UploadRefused("A file with this name is already in this session.")

        prepared = prepare_document(
            CorpusDocument(workspace=workspace, document=upload.name, path=upload.path),
            encoder or TiktokenEncoder(),
        )
        if prepared.error:
            raise UploadRefused(plain_reason(prepared.error))
        if prepared.estimated_tokens > MAX_FILE_TOKENS:
            raise UploadRefused(
                f"The file holds too much text: {prepared.estimated_tokens:,} tokens. The limit "
                f"is {MAX_FILE_TOKENS:,} tokens a file."
            )
        web_sessions.claim_content(session_factory, workspace, pdf_pages, prepared.estimated_tokens)
        claimed = (pdf_pages, prepared.estimated_tokens)
        _update_job(session_factory, job_id, pages_total=prepared.page_count)

        cache = EmbeddingCache(session_factory)
        vectors: list[list[float] | None] = [None] * len(prepared.chunks)
        for pages_done, positions in page_batches(prepared.chunks, prepared.page_count):
            embedded = embed_with_cache(
                embedder,
                cache,
                workspace,
                model,
                [prepared.chunks[p].text for p in positions],
                [prepared.chunks[p].token_count for p in positions],
                embed=capped_embed(session_factory, workspace),
            )
            for position, vector in zip(positions, embedded.vectors, strict=True):
                vectors[position] = vector
            _update_job(session_factory, job_id, pages_done=pages_done)

        store_document(session_factory, prepared, vectors, model)  # type: ignore[arg-type]
        stored = True
        _finish(session_factory, job_id, "done")
    except (UploadRefused, LimitReached) as exc:
        _finish_quietly(session_factory, job_id, str(exc))
    except EmbeddingError as exc:
        log.error("upload job %s: embedding failed (%s)", job_id, type(exc).__name__)
        _finish_quietly(session_factory, job_id, EMBEDDING_FAILED)
    except Exception as exc:  # noqa: BLE001 - logged by type only, never by message
        log.error("upload job %s: failed (%s)", job_id, type(exc).__name__)
        _finish_quietly(session_factory, job_id, UNEXPECTED)
    finally:
        upload.path.unlink(missing_ok=True)
        if claimed is not None and not stored:
            _release_quietly(session_factory, workspace, *claimed)


def _release_quietly(
    session_factory: sessionmaker[Session], workspace: str, pdf_pages: int, tokens: int
) -> None:
    try:
        web_sessions.release_content(session_factory, workspace, pdf_pages, tokens)
    except Exception as exc:  # noqa: BLE001 - logged by type only
        log.error("upload job: quota not given back (%s)", type(exc).__name__)


def _finish_quietly(session_factory: sessionmaker[Session], job_id: int, reason: str) -> None:
    try:
        _finish(session_factory, job_id, "failed", reason)
    except Exception as exc:  # noqa: BLE001 - the job row cannot be written; say so by type only
        log.error("upload job %s: status not saved (%s)", job_id, type(exc).__name__)


# --- the sample document ---------------------------------------------------------------------

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "nist-ai-rmf-1-0" / "NIST.AI.100-1.pdf"
SAMPLE_CAP_USD = 0.01


@dataclass(frozen=True)
class SampleResult:
    pages: int
    chunks: int
    tokens: int
    worst_case_usd: float  # the tokens at the embedding price, rounded up
    stored: bool
    ledger_rows: int = 0  # the spend ledger's rows this run wrote
    spent_usd: float = 0.0  # what they settled at


def ingest_sample(
    factory: sessionmaker[Session],
    path: Path = SAMPLE_FILE,
    *,
    dry_run: bool,
    max_cost_usd: float = SAMPLE_CAP_USD,
    embedder: Embedder | None = None,
    encoder: Encoder | None = None,
    model: str = EMBEDDING_MODEL,
) -> SampleResult:
    """Read, cut, embed and store the sample document in its own workspace, once.

    The same steps as an upload: the real type and page checks, ``prepare_document`` (with the
    ingestion scan), and embedding through ``capped_embed``, so every request is reserved
    against both global caps first and recorded in the spend ledger under the sample's
    workspace. Run by the database owner: the web app's own login cannot write the sample.

    A dry run reads and counts only: nothing is embedded, stored or recorded. A real run is
    refused before any request if the worst case is over ``max_cost_usd``, or if the sample is
    already stored (so it is never paid for twice)."""
    workspace = web_sessions.SAMPLE_WORKSPACE
    upload = SavedUpload(path=path, name=path.name, declared_format="pdf")
    check_real_type(upload)
    pages = count_pdf_pages(path)
    if pages > MAX_PDF_PAGES:
        raise UploadRefused(f"The PDF has {pages} pages. The limit is {MAX_PDF_PAGES} pages.")
    prepared = prepare_document(
        CorpusDocument(workspace=workspace, document=path.name, path=path),
        encoder or TiktokenEncoder(),
    )
    if prepared.error:
        raise UploadRefused(plain_reason(prepared.error))
    tokens = prepared.estimated_tokens
    worst = web_sessions.embedding_worst_case(tokens)
    counted = SampleResult(prepared.page_count, len(prepared.chunks), tokens, float(worst), False)
    if dry_run:
        return counted
    if worst > Decimal(str(max_cost_usd)):
        raise UploadRefused(f"The worst case, ${worst}, is over the cap of ${max_cost_usd}.")
    with factory() as session, session.begin():
        before = session.scalar(select(func.coalesce(func.max(WebSpend.id), 0)))
        scope_to_workspace(session, workspace)  # as rag_app, bound to the sample
        if session.scalar(
            select(func.count()).select_from(Document).where(Document.workspace_id == workspace)
        ):
            raise UploadRefused("The sample document is already stored.")
    if embedder is None:
        raise ValueError("a real run needs an embedder")
    embedded = embed_with_cache(
        embedder,
        EmbeddingCache(factory),
        workspace,
        model,
        [c.text for c in prepared.chunks],
        [c.token_count for c in prepared.chunks],
        embed=capped_embed(factory, workspace),
    )
    store_document(factory, prepared, embedded.vectors, model)  # type: ignore[arg-type]
    with factory() as session:
        rows = session.scalars(
            select(WebSpend).where(WebSpend.id > before, WebSpend.workspace_id == workspace)
        ).all()
    spent = sum((r.spent_usd or r.reserved_usd for r in rows), Decimal(0))
    return SampleResult(
        counted.pages, counted.chunks, tokens, float(worst), True, len(rows), float(spent)
    )


def main(argv: list[str] | None = None) -> int:
    """``uv run python -m src.api.jobs ingest-sample --dry-run``, then ``--yes``: run by hand,
    as the database owner. Prints counts and dollars only."""
    import argparse

    from src.common.config import MissingSettingError, get_settings
    from src.common.db import make_engine, make_session_factory
    from src.ingestion.embedder import OpenAIEmbedder

    parser = argparse.ArgumentParser(description="Store the sample document in web-sample.")
    parser.add_argument("command", choices=["ingest-sample"])
    parser.add_argument("--dry-run", action="store_true", help="count only: spend nothing")
    parser.add_argument("--yes", action="store_true", help="confirm that this run may spend")
    parser.add_argument("--max-cost-usd", type=float, default=SAMPLE_CAP_USD)
    args = parser.parse_args(argv)
    if not args.dry_run and not args.yes:
        print("This would spend money. Run with --dry-run first, then add --yes to go ahead.")
        return 2
    if not SAMPLE_FILE.exists():
        print("The sample file is not in data/ (see eval/sources.md).")
        return 2
    try:
        factory = make_session_factory(make_engine())
        embedder = None
        if not args.dry_run:
            key = get_settings().openai_api_key
            if key is None:
                raise MissingSettingError("OPENAI_API_KEY is not set.")
            embedder = OpenAIEmbedder(key, max_retries=0)  # never sent twice unseen
        before = web_sessions.spend_report(factory, web_sessions.utc_now())
        result = ingest_sample(
            factory, dry_run=args.dry_run, max_cost_usd=args.max_cost_usd, embedder=embedder
        )
        after = web_sessions.spend_report(factory, web_sessions.utc_now())
    except (MissingSettingError, UploadRefused, LimitReached) as exc:
        print(exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - the type only, never the message
        print(f"The sample could not be stored: {type(exc).__name__}")
        return 1
    print(
        f"pages {result.pages}, chunks {result.chunks}, tokens {result.tokens:,}, "
        f"worst case ${result.worst_case_usd:.6f}, cap ${args.max_cost_usd:.2f}"
    )
    print(f"global caps before: today ${before.today:.6f}, total ${before.total:.6f}")
    if args.dry_run:
        print("Dry run: nothing embedded, stored or recorded.")
        return 0
    print(
        f"stored {result.stored}, ledger rows {result.ledger_rows}, spent ${result.spent_usd:.6f}"
    )
    print(f"global caps after: today ${after.today:.6f}, total ${after.total:.6f}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
