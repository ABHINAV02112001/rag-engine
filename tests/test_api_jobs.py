"""The web app's upload job (src/api/jobs.py). Free: a fake embedder, and the OpenAI address
pointed at a closed local port, so nothing can leave the machine even by mistake.

Every job here runs under the web app's own login: the session factory's connections act as
rag_web (SET SESSION AUTHORIZATION, which also makes session_user rag_web, as a login would), so
the row-level security of migrations 0006 and 0007 binds every statement the job sends.
"""

import io
import logging
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

import src.api.jobs as jobs
from eval.redteam import WRITERS
from src.api.jobs import (
    EMBEDDING_FAILED,
    MAX_PDF_PAGES,
    SavedUpload,
    UploadRefused,
    create_job,
    display_name,
    page_batches,
    run_job,
    save_upload,
)
from src.common.db import WEB_ROLE
from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document, IngestJob
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.chunking import Chunk as TextChunk
from src.ingestion.embedder import EmbeddingError, EmbeddingResult
from src.ingestion.formats import MAX_FILE_BYTES
from tests.conftest import WEB_TEST_WORKSPACE
from tests.pdf_fixtures import make_pdf
from tests.test_ingestion_chunking import WordEncoder

WORKSPACE = WEB_TEST_WORKSPACE
TITLE = "Quillmoor Ledger Cooperative"
# Made-up words that appear only in the uploaded files and in their names, so a log can be
# searched for them.
FILE_WORD = "Zorvexilquant"
NAME_WORD = "Pellbridgename"
PARAGRAPHS = [
    f"The {FILE_WORD} cooperative was founded by Ansel Varrow in the town of Tessel.",
    "In its first season the cooperative counted 41 members and kept 12 ledgers.",
    "Its members meet twice a year in the old granary on Tessel Street.",
]


def page_text(n: int) -> str:
    """About a page of words (900), so each PDF page fills about one chunk, as a real page does."""
    return " ".join(f"p{n}w{i}" for i in range(900))


EXTENSION = {"pdf": ".pdf", "docx": ".docx", "text": ".txt", "markdown": ".md", "html": ".html"}


pytestmark = pytest.mark.usefixtures("no_network")


class FakeEmbedder:
    """Embeds without a network. ``fail_on`` makes that request (counted from 1) fail;
    ``seen_progress`` records the job's pages done as each request is sent."""

    def __init__(self, fail_on: int | None = None, watch=None) -> None:
        self.model = EMBEDDING_MODEL
        self.fail_on = fail_on
        self.watch = watch
        self.requests = 0
        self.sizes: list[int] = []  # texts per request
        self.seen_progress: list[int] = []

    def embed_batch(self, texts) -> EmbeddingResult:
        self.requests += 1
        self.sizes.append(len(texts))
        if self.watch is not None:
            self.seen_progress.append(self.watch())
        if self.requests == self.fail_on:
            raise EmbeddingError("embedding request failed: APIConnectionError")
        vectors = []
        for t in texts:
            v = [0.0] * EMBEDDING_DIMENSIONS
            v[len(t) % EMBEDDING_DIMENSIONS] = 1.0
            vectors.append(v)
        return EmbeddingResult(vectors=vectors, billed_tokens=sum(len(t.split()) for t in texts))


def write(tmp_path: Path, fmt: str, stem: str = "notes") -> Path:
    path = tmp_path / f"{stem}{EXTENSION[fmt]}"
    WRITERS[fmt](path, TITLE, PARAGRAPHS, None)
    return path


def upload(path: Path, folder: Path, name: str | None = None) -> SavedUpload:
    with path.open("rb") as f:
        return save_upload(f, name or path.name, folder)


def job(owner: Engine, job_id: int) -> IngestJob:
    with Session(owner) as s:
        return s.get(IngestJob, job_id)


def stored(owner: Engine) -> tuple[int, int]:
    with Session(owner) as s:
        return (
            s.scalar(select(func.count()).select_from(Document)),
            s.scalar(select(func.count()).select_from(Chunk)),
        )


def run(
    saved: SavedUpload, factory: sessionmaker[Session], embedder=None, workspace: str = WORKSPACE
) -> int:
    job_id = create_job(factory, workspace, saved.name)
    run_job(
        job_id,
        saved,
        workspace,
        session_factory=factory,
        embedder=embedder or FakeEmbedder(),
        encoder=WordEncoder(),
    )
    return job_id


# --- one tiny file per supported format ---------------------------------------------------


@pytest.mark.parametrize("fmt", ["pdf", "docx", "text", "markdown", "html"])
def test_a_tiny_file_of_each_format_is_stored_in_its_workspace(
    tmp_path, owner, web_factory, fmt
) -> None:
    saved = upload(write(tmp_path, fmt), tmp_path / "uploads")
    job_id = run(saved, web_factory)
    finished = job(owner, job_id)
    assert (finished.status, finished.error) == ("done", None)
    assert finished.pages_done == finished.pages_total == 1
    assert finished.finished_at is not None
    with Session(owner) as s:
        document = s.scalars(select(Document)).one()
        texts = s.scalars(select(Chunk.text)).all()
    assert (document.workspace_id, document.name, document.source_format) == (
        WORKSPACE,
        f"notes{EXTENSION[fmt]}",
        fmt,
    )
    assert texts and all(c for c in texts) and any(FILE_WORD in t for t in texts)
    assert not saved.path.exists()  # the temporary copy is gone


def test_the_upload_is_saved_under_a_generated_name_and_the_visitor_s_name_is_display_text(
    tmp_path,
) -> None:
    folder = tmp_path / "uploads"
    saved = upload(write(tmp_path, "pdf"), folder, name=f"..\\..\\etc/{NAME_WORD}\x07 \n.pdf")
    assert saved.path.parent == folder
    assert NAME_WORD not in saved.path.name and saved.path.suffix == ".pdf"
    assert len(saved.path.stem) == 32 and int(saved.path.stem, 16) >= 0
    assert saved.name == f"{NAME_WORD} .pdf"  # no folders, no control characters
    assert display_name(None) == display_name("") == "upload"


def test_no_real_file_name_is_cut_and_a_longer_one_keeps_its_extension() -> None:
    longest = "é" * 251 + ".pdf"  # 255 characters: as long as a file's name can be
    assert display_name(longest) == longest
    for extension in EXTENSION.values():
        cut = display_name("a" * 500 + extension)
        assert len(cut) == 255 and cut.endswith("a" + extension)
    assert display_name("a" * 500) == "a" * 255
    assert len(display_name("a" * 500 + "." + "b" * 500)) == 255


@pytest.mark.parametrize("extension", sorted(jobs.UPLOAD_FORMATS))
@pytest.mark.parametrize("length", [196, 197, 200, 240, 250, 500])
def test_the_type_is_read_from_the_whole_name_however_long(tmp_path, extension, length) -> None:
    name = "a" * length + extension
    saved = jobs.save_upload(io.BytesIO(b"text"), name, tmp_path)
    assert saved.declared_format == jobs.UPLOAD_FORMATS[extension]
    assert saved.path.suffix == jobs.SAVED_SUFFIX[saved.declared_format]
    # The refusal still fires, also where cutting the name would leave an accepted ending.
    for wrong in ("a" * length + ".exe", "a" * length + extension + "xyz", "a" * length):
        with pytest.raises(jobs.UploadRefused, match="not accepted"):
            jobs.save_upload(io.BytesIO(b"text"), wrong, tmp_path)


def test_two_long_names_that_differ_only_at_the_end_are_two_files(
    tmp_path, web_factory, owner
) -> None:
    for ending in ("first", "second"):
        name = "a" * 230 + f" {ending}.pdf"
        saved = upload(write(tmp_path, "pdf"), tmp_path / "uploads", name=name)
        finished = job(owner, run(saved, web_factory))
        assert (finished.status, finished.error, finished.file_name) == ("done", None, name)


# --- refusals: each one stores nothing, embeds nothing and leaves no temporary file -------


def refused(tmp_path: Path, factory, saved: SavedUpload, owner: Engine) -> str:
    embedder = FakeEmbedder()
    job_id = run(saved, factory, embedder)
    finished = job(owner, job_id)
    assert finished.status == "failed" and finished.finished_at is not None
    assert embedder.requests == 0  # nothing was embedded
    assert stored(owner) == (0, 0)
    assert not saved.path.exists()
    return finished.error


@pytest.mark.parametrize(
    ("content_fmt", "named"),
    [("docx", "x.pdf"), ("text", "x.pdf"), ("pdf", "x.docx"), ("text", "x.docx"),
     ("pdf", "x.txt"), ("docx", "x.md"), ("pdf", "x.html")],
)  # fmt: skip
def test_a_file_whose_content_disagrees_with_its_name_is_refused(
    tmp_path, owner, web_factory, content_fmt, named
) -> None:
    saved = upload(write(tmp_path, content_fmt), tmp_path / "uploads", name=named)
    error = refused(tmp_path, web_factory, saved, owner)
    assert "does not match its name" in error


@pytest.mark.parametrize(
    ("content", "named"),
    [
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "photo.pdf"),  # a picture renamed
        (b"PK\x03\x04" + b"\x00" * 64, "archive.docx"),  # a zip that is not a Word file
        (b"MZ\x90\x00" + b"\x00" * 64, "program.txt"),  # a program renamed
    ],
)
def test_a_file_of_the_wrong_real_type_is_refused(
    tmp_path, owner, web_factory, content, named
) -> None:
    saved = save_upload(io.BytesIO(content), named, tmp_path / "uploads")
    assert "does not match its name" in refused(tmp_path, web_factory, saved, owner)


def test_a_real_zip_that_is_not_a_word_file_is_refused(tmp_path, owner, web_factory) -> None:
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:  # a spreadsheet's layout, renamed .docx
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", "<workbook/>")
    saved = save_upload(io.BytesIO(buffer.getvalue()), "sheet.docx", tmp_path / "uploads")
    assert "does not match its name" in refused(tmp_path, web_factory, saved, owner)


@pytest.mark.parametrize("named", ["picture.png", "sheet.xlsx", "old.doc", "noextension"])
def test_a_type_that_is_not_accepted_is_refused_before_anything_is_saved(tmp_path, named) -> None:
    folder = tmp_path / "uploads"
    with pytest.raises(UploadRefused, match="not accepted"):
        save_upload(io.BytesIO(b"some bytes"), named, folder)
    assert not folder.exists() or not any(folder.iterdir())


def test_an_empty_file_is_refused_and_nothing_is_kept(tmp_path) -> None:
    folder = tmp_path / "uploads"
    with pytest.raises(UploadRefused, match="empty"):
        save_upload(io.BytesIO(b""), "notes.txt", folder)
    assert not any(folder.iterdir())


def test_a_file_over_the_size_limit_is_refused_and_nothing_is_kept(tmp_path, monkeypatch) -> None:
    assert jobs.MAX_UPLOAD_BYTES == MAX_FILE_BYTES == 20 * 1024 * 1024
    monkeypatch.setattr(jobs, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(jobs, "WRITE_BLOCK_BYTES", 100)
    folder = tmp_path / "uploads"
    with pytest.raises(UploadRefused, match="too large"):
        save_upload(io.BytesIO(b"x" * 1001), "notes.txt", folder)
    assert not any(folder.iterdir())
    assert save_upload(io.BytesIO(b"x" * 1000), "notes.txt", folder).path.exists()  # at the limit


def test_a_pdf_over_the_page_limit_is_refused_before_its_text_is_read(
    tmp_path, owner, web_factory, monkeypatch
) -> None:
    path = tmp_path / "long.pdf"
    path.write_bytes(make_pdf(["page text"] * (MAX_PDF_PAGES + 1)))
    monkeypatch.setattr(jobs, "prepare_document", lambda *a, **k: pytest.fail("text was read"))
    error = refused(tmp_path, web_factory, upload(path, tmp_path / "uploads"), owner)
    assert error == "The PDF has 201 pages. The limit is 200 pages a file."


def test_a_pdf_at_the_page_limit_is_accepted(tmp_path, owner, web_factory) -> None:
    path = tmp_path / "long.pdf"
    path.write_bytes(make_pdf([page_text(n) for n in range(MAX_PDF_PAGES)]))
    job_id = run(upload(path, tmp_path / "uploads"), web_factory)
    assert job(owner, job_id).status == "done"


def test_a_file_over_the_token_limit_is_refused_before_anything_is_embedded(
    tmp_path, owner, web_factory, monkeypatch
) -> None:
    monkeypatch.setattr(jobs, "MAX_FILE_TOKENS", 20)
    error = refused(tmp_path, web_factory, upload(write(tmp_path, "text"), tmp_path / "u"), owner)
    assert error.startswith("The file holds too much text:") and "limit is 20 tokens" in error


def test_a_scanned_pdf_is_refused(tmp_path, owner, web_factory) -> None:
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_pdf(["", "", ""]))  # pages with no text layer
    error = refused(tmp_path, web_factory, upload(path, tmp_path / "uploads"), owner)
    assert "scanned" in error.lower()


@pytest.mark.parametrize(("content", "named"), [(b"   \n\t\n", "blank.txt"), (b"\n", "b.md")])
def test_a_file_with_no_text_is_refused(tmp_path, owner, web_factory, content, named) -> None:
    saved = save_upload(io.BytesIO(content), named, tmp_path / "uploads")
    assert "no extractable text" in refused(tmp_path, web_factory, saved, owner).lower()


def test_a_damaged_pdf_is_refused_in_plain_words(tmp_path, owner, web_factory) -> None:
    saved = save_upload(io.BytesIO(b"%PDF-1.4\nnot really a pdf"), "x.pdf", tmp_path / "u")
    error = refused(tmp_path, web_factory, saved, owner)
    assert error == "The PDF could not be opened."


def test_a_second_file_with_the_same_name_is_refused(tmp_path, owner, web_factory) -> None:
    run(upload(write(tmp_path, "text"), tmp_path / "uploads"), web_factory)
    again = upload(write(tmp_path, "text"), tmp_path / "uploads")
    embedder = FakeEmbedder()
    job_id = run(again, web_factory, embedder)
    assert job(owner, job_id).error == "A file with this name is already in this session."
    assert embedder.requests == 0 and stored(owner)[0] == 1 and not again.path.exists()


# --- progress, failures and the web login ---------------------------------------------------


def test_progress_rises_batch_by_batch_and_ends_at_the_page_count(
    tmp_path, owner, web_factory
) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf([page_text(n) for n in range(1, 26)]))
    saved = upload(path, tmp_path / "uploads")
    job_id = create_job(web_factory, WORKSPACE, saved.name)
    embedder = FakeEmbedder(watch=lambda: job(owner, job_id).pages_done)
    run_job(
        job_id, saved, WORKSPACE, session_factory=web_factory, embedder=embedder,
        encoder=WordEncoder(),
    )  # fmt: skip
    finished = job(owner, job_id)
    assert embedder.seen_progress == [0, 10, 20]  # one request per batch of 10 pages
    assert (finished.status, finished.pages_done, finished.pages_total) == ("done", 25, 25)


def test_page_batches_group_chunks_by_their_first_page() -> None:
    chunks = [
        TextChunk(index=i, text="t", token_count=1, pages=pages)
        for i, pages in enumerate([[1], [9, 10], [10, 11], [11], [25]])
    ]
    assert page_batches(chunks, 25) == [(10, [0, 1, 2]), (20, [3]), (25, [4])]
    assert page_batches(chunks[:1], 1) == [(1, [0])]


def test_a_job_that_fails_partway_stores_nothing_keeps_the_paid_vectors_and_its_file_is_gone(
    tmp_path, owner, web_factory
) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf([page_text(n) for n in range(1, 26)]))
    saved = upload(path, tmp_path / "uploads")
    embedder = FakeEmbedder(fail_on=2)
    job_id = run(saved, web_factory, embedder)
    finished = job(owner, job_id)
    assert (finished.status, finished.error) == ("failed", EMBEDDING_FAILED)
    assert finished.pages_done == 10  # the first batch was done
    assert embedder.requests == 2  # the failed request was not sent again
    assert stored(owner) == (0, 0)
    with Session(owner) as s:  # the first batch's vectors were paid for and stay cached
        cached = s.scalar(select(func.count()).select_from(text("embedding_cache")))
    assert cached == embedder.sizes[0] > 0
    assert not saved.path.exists()


def test_a_failure_while_storing_stores_nothing(tmp_path, owner, web_factory, monkeypatch) -> None:
    def broken_store(*args, **kwargs):
        raise RuntimeError("store failed")

    monkeypatch.setattr(jobs, "store_document", broken_store)
    saved = upload(write(tmp_path, "html"), tmp_path / "uploads")
    job_id = run(saved, web_factory)
    assert job(owner, job_id).error == jobs.UNEXPECTED
    assert stored(owner) == (0, 0) and not saved.path.exists()


def test_the_job_runs_under_the_web_login_and_cannot_store_outside_a_session_workspace(
    tmp_path, owner, web_factory
) -> None:
    with web_factory() as s:
        assert s.execute(text("SELECT session_user")).scalar_one() == WEB_ROLE
    with owner.begin() as conn:  # a job row for a workspace the web login may not write
        conn.execute(text("ALTER TABLE ingest_jobs DROP CONSTRAINT fk_ingest_jobs_session"))
    try:
        saved = upload(write(tmp_path, "text"), tmp_path / "uploads")
        job_id = run(saved, web_factory, workspace="eval-golden")
        assert job(owner, job_id).status == "failed"
        assert stored(owner) == (0, 0) and not saved.path.exists()
    finally:
        with owner.begin() as conn:
            conn.execute(text("DELETE FROM ingest_jobs"))
            conn.execute(
                text(
                    "ALTER TABLE ingest_jobs ADD CONSTRAINT fk_ingest_jobs_session FOREIGN KEY "
                    "(workspace_id) REFERENCES web_sessions (workspace_id) ON DELETE CASCADE"
                )
            )


def test_the_web_app_s_embedder_makes_no_retries_and_the_ingest_command_s_keeps_its_own() -> None:
    from pydantic import SecretStr

    from src.ingestion.embedder import OpenAIEmbedder

    assert OpenAIEmbedder(SecretStr("sk-test"))._client.max_retries == 6
    assert OpenAIEmbedder(SecretStr("sk-test"), max_retries=0)._client.max_retries == 0


# --- nothing from the file reaches the logs ----------------------------------------------


def test_no_file_name_or_file_text_reaches_the_logs(
    tmp_path, owner, web_factory, caplog, capsys, monkeypatch
) -> None:
    caplog.set_level(logging.DEBUG)
    name = f"{NAME_WORD}.pdf"
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf([f"{FILE_WORD} {page_text(n)}" for n in range(1, 13)]))
    run(upload(path, tmp_path / "uploads", name=name), web_factory)  # succeeds
    run(upload(path, tmp_path / "uploads", name=f"b{name}"), web_factory, FakeEmbedder(fail_on=1))

    def boom(*args, **kwargs):
        raise RuntimeError(f"{FILE_WORD} {NAME_WORD}")  # an error whose message holds both

    monkeypatch.setattr(jobs, "prepare_document", boom)
    run(upload(path, tmp_path / "uploads", name=f"c{name}"), web_factory)
    out = capsys.readouterr()
    logged = caplog.text + out.out + out.err
    assert "upload job" in caplog.text  # the failures were logged, by type only
    assert FILE_WORD not in logged and NAME_WORD not in logged
    with Session(owner) as s:
        errors = s.scalars(select(IngestJob.error).where(IngestJob.error.is_not(None))).all()
    assert errors and not any(FILE_WORD in e or NAME_WORD in e for e in errors)


# --- the sample document -----------------------------------------------------------------------


SAMPLE = "web-sample"


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    path.write_bytes(make_pdf([page_text(n) for n in range(1, 6)]))
    return path


def sample_rows(owner: Engine) -> tuple[int, int, int]:
    """Documents and chunks in the sample's workspace, and spend-ledger rows charged to it."""
    with Session(owner) as s:
        return (
            s.scalar(
                select(func.count()).select_from(Document).where(Document.workspace_id == SAMPLE)
            ),
            s.scalar(select(func.count()).select_from(Chunk).where(Chunk.workspace_id == SAMPLE)),
            s.scalar(text("SELECT count(*) FROM web_spend WHERE workspace_id = 'web-sample'")),
        )


def ingest(owner: Engine, path: Path, embedder=None, **kwargs):
    return jobs.ingest_sample(
        sessionmaker(owner),
        path,
        embedder=embedder or FakeEmbedder(),
        encoder=WordEncoder(),
        **kwargs,
    )


def test_the_sample_s_dry_run_counts_and_spends_stores_and_records_nothing(
    owner, sample_pdf
) -> None:
    embedder = FakeEmbedder()
    result = ingest(owner, sample_pdf, embedder, dry_run=True)
    assert (result.pages, result.stored) == (5, False)
    assert result.chunks > 0 and result.tokens > 0
    assert result.worst_case_usd == float(jobs.web_sessions.embedding_worst_case(result.tokens))
    assert embedder.requests == 0
    assert sample_rows(owner) == (0, 0, 0)


def test_the_sample_is_stored_as_counted_and_its_spend_is_in_the_ledger_and_the_caps(
    owner, web_factory, sample_pdf
) -> None:
    counted = ingest(owner, sample_pdf, dry_run=True)
    before = jobs.web_sessions.spend_report(web_factory, jobs.web_sessions.utc_now())
    result = ingest(owner, sample_pdf, dry_run=False)
    documents, chunks, ledger_rows = sample_rows(owner)
    assert (documents, chunks, result.chunks) == (1, counted.chunks, counted.chunks)
    assert result.stored and ledger_rows == result.ledger_rows > 0
    with Session(owner) as s:
        assert not s.scalar(text("SELECT count(*) FROM web_spend WHERE spent_usd IS NULL"))
    after = jobs.web_sessions.spend_report(web_factory, jobs.web_sessions.utc_now())
    seen = Decimal(str(result.spent_usd))
    assert (after.today - before.today, after.total - before.total) == (seen, seen)
    assert 0 < result.spent_usd <= result.worst_case_usd


def test_the_sample_is_never_paid_for_twice(owner, sample_pdf) -> None:
    ingest(owner, sample_pdf, dry_run=False)
    embedder = FakeEmbedder()
    with pytest.raises(UploadRefused, match="already stored"):
        ingest(owner, sample_pdf, embedder, dry_run=False)
    assert embedder.requests == 0
    assert sample_rows(owner)[0] == 1


def test_a_sample_over_its_cap_is_refused_before_any_request(owner, sample_pdf) -> None:
    embedder = FakeEmbedder()
    with pytest.raises(UploadRefused, match="over the cap"):
        ingest(owner, sample_pdf, embedder, dry_run=False, max_cost_usd=0.000001)
    assert embedder.requests == 0
    assert sample_rows(owner) == (0, 0, 0)


def test_a_full_global_cap_refuses_the_sample_before_any_request(owner, sample_pdf) -> None:
    with Session(owner) as s, s.begin():
        s.execute(
            text(
                "INSERT INTO web_spend (workspace_id, kind, reserved_usd, spent_usd, created_at, "
                "settled_at) VALUES (NULL, 'answer', 1.00, 1.00, now(), now())"
            )
        )
    embedder = FakeEmbedder()
    with pytest.raises(jobs.LimitReached):
        ingest(owner, sample_pdf, embedder, dry_run=False)
    assert embedder.requests == 0
    assert sample_rows(owner) == (0, 0, 0)


def test_the_web_login_can_read_the_sample_but_the_command_cannot_be_run_by_it(
    owner, web_factory, sample_pdf
) -> None:
    ingest(owner, sample_pdf, dry_run=False)
    with web_factory() as session:
        jobs.scope_to_workspace(session, SAMPLE)
        assert session.scalar(select(func.count()).select_from(Chunk)) > 0
    with pytest.raises(Exception):  # noqa: B017 - the database's own refusal, of any kind
        jobs.ingest_sample(
            web_factory, sample_pdf, dry_run=False, embedder=FakeEmbedder(), encoder=WordEncoder()
        )


def test_the_sample_command_refuses_a_real_run_without_yes(capsys, monkeypatch) -> None:
    def no_database(*args, **kwargs):
        raise AssertionError("the command connected to a database")

    monkeypatch.setattr("src.common.db.make_engine", no_database)
    assert jobs.main(["ingest-sample"]) == 2
    assert "--dry-run first" in capsys.readouterr().out


# --- CSV uploads -------------------------------------------------------------------------------

CSV_TABLE = b"name,count\n" + b"".join(b"item%d,%d\n" % (n, n) for n in range(1, 41))


def csv_upload(tmp_path: Path, content: bytes, named: str = "prices.csv") -> SavedUpload:
    return save_upload(io.BytesIO(content), named, tmp_path / "uploads")


def test_a_csv_upload_is_stored_as_csv_cited_by_file_name_and_rows(
    tmp_path, owner, web_factory
) -> None:
    saved = csv_upload(tmp_path, CSV_TABLE)
    assert saved.declared_format == "csv" and saved.path.suffix == ".csv"
    job_id = run(saved, web_factory)
    assert job(owner, job_id).status == "done"
    with Session(owner) as s:
        assert s.scalar(select(Document.source_format)) == "csv"
        sections = s.scalars(select(Chunk.section).order_by(Chunk.chunk_index)).all()
    assert sections and all(section[0] == "prices.csv" for section in sections)
    assert sections[0][1].startswith("rows 2-") and sections[-1][1].endswith("41")


@pytest.mark.parametrize(
    "content",
    [b'name,notes\nalpha,"broken"quote\n', b'a,"never closed\n', b"\x00\x01\x02 binary"],
)
def test_a_file_named_csv_that_does_not_parse_is_refused_before_anything_is_embedded(
    tmp_path, owner, web_factory, content
) -> None:
    error = refused(tmp_path, web_factory, csv_upload(tmp_path, content), owner)
    assert error == (
        "The file's content does not match its name: it is named as a CSV file, but it is not one."
    )


def test_the_token_limit_applies_to_a_csv_header_repeats_included(
    tmp_path, owner, web_factory, monkeypatch
) -> None:
    monkeypatch.setattr(jobs, "MAX_FILE_TOKENS", 20)
    error = refused(tmp_path, web_factory, csv_upload(tmp_path, CSV_TABLE), owner)
    assert error.startswith("The file holds too much text:") and "limit is 20 tokens" in error


def test_csv_is_named_among_the_accepted_types() -> None:
    assert "CSV" in jobs.ACCEPTED and jobs.UPLOAD_FORMATS[".csv"] == "csv"
