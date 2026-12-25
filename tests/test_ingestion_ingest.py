import io
from pathlib import Path
from types import SimpleNamespace

import docx
import pytest
from alembic import command as alembic_command
from PIL import Image
from pydantic import SecretStr
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

import src.common.db as db_module
import src.ingestion.ingest as ingest_module
import src.ingestion.parsers as parsers
import src.ingestion.pdf_text as pdf_text
from src.common.config import Settings
from src.common.db import make_engine
from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document
from src.common.types import PageText, ParsedDocument
from src.ingestion.cache import EmbeddingCache, file_sha256
from src.ingestion.chunking import EMBEDDING_MODEL, TiktokenEncoder
from src.ingestion.corpus import CorpusDocument
from src.ingestion.embedder import (
    LARGE_EMBEDDING_MODEL,
    EmbeddingError,
    EmbeddingResult,
    cost_usd,
)
from src.ingestion.formats import DocxParser, HtmlParser, MarkdownParser, TextParser
from src.ingestion.ingest import (
    PARSER,
    IngestResult,
    WorkspaceSummary,
    dollars,
    fill_text_counts,
    ingest,
    main,
    plan_documents,
    print_fill_result,
    print_result,
    storable_problem,
    store_document,
)
from src.retrieval.vector import search
from tests.conftest import alembic_config, temporary_database
from tests.pdf_fixtures import write_encrypted_pdf, write_pdf
from tests.test_ingestion_chunking import WordEncoder, words
from tests.test_ingestion_formats import FULL_PAGE

pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables


class FakeEmbedder:
    """Embeds without a network. Billed tokens equal the number of words (our fake tokens)."""

    def __init__(self, error: Exception | None = None, model: str = EMBEDDING_MODEL) -> None:
        self.model = model
        self.error = error
        self.requests: list[list[str]] = []

    def embed_batch(self, texts) -> EmbeddingResult:
        self.requests.append(list(texts))
        if self.error is not None:
            raise self.error
        vectors = []
        for t in texts:
            v = [0.0] * EMBEDDING_DIMENSIONS
            v[len(t) % EMBEDDING_DIMENSIONS] = 1.0
            vectors.append(v)
        return EmbeddingResult(vectors=vectors, billed_tokens=sum(len(t.split()) for t in texts))


class ForbiddenEmbedder:
    model = EMBEDDING_MODEL

    def embed_batch(self, texts):
        raise AssertionError("nothing may be embedded in this run")


@pytest.fixture
def factory(engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


@pytest.fixture(autouse=True)
def empty_embedding_cache(engine) -> None:
    """Vectors cached by one test must not be found by the next."""
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE embedding_cache"))


def make_doc(
    tmp_path: Path, name: str, page_texts: list[str], workspace: str = "ws"
) -> CorpusDocument:
    path = write_pdf(tmp_path / f"{name}.pdf", page_texts)
    return CorpusDocument(workspace=workspace, document=name, path=path)


def run(docs, factory, embedder, *, dry_run=False, **kwargs) -> IngestResult:
    return ingest(
        docs,
        session_factory=factory,
        embedder=embedder,
        dry_run=dry_run,
        encoder=WordEncoder(),
        **kwargs,
    )


def counts(factory) -> tuple[int, int]:
    with factory() as s:
        return s.scalar(select(func.count()).select_from(Document)), s.scalar(
            select(func.count()).select_from(Chunk)
        )


# --- storing ------------------------------------------------------------------------------


def test_a_real_run_stores_documents_and_chunks_with_the_model_name(tmp_path, factory) -> None:
    docs = [
        make_doc(tmp_path, "a", [words(0, 30), words(30, 30)]),
        make_doc(tmp_path, "b", [words(0, 10)]),
    ]
    result = run(docs, factory, FakeEmbedder())
    assert result.ok and result.workspaces["ws"].stored_now == 2

    with factory() as s:
        a = s.scalar(select(Document).where(Document.name == "a"))
        assert (a.workspace_id, a.page_count, a.parser) == ("ws", 2, PARSER)
        assert len(a.file_sha256) == 64
        chunk = s.scalar(select(Chunk).where(Chunk.document_id == a.id))
        assert chunk.workspace_id == "ws" and chunk.embedding_model == EMBEDDING_MODEL
        assert chunk.pages == [1, 2] and chunk.chunk_index == 0 and chunk.token_count == 60
        assert len(chunk.embedding) == EMBEDDING_DIMENSIONS
    assert counts(factory) == (2, 2)


def test_long_documents_store_every_chunk_in_order(tmp_path, factory) -> None:
    run([make_doc(tmp_path, "long", [words(0, 2000)])], factory, FakeEmbedder())
    with factory() as s:
        rows = s.execute(
            select(Chunk.chunk_index, Chunk.token_count).order_by(Chunk.chunk_index)
        ).all()
    assert [tuple(r) for r in rows] == [(0, 800), (1, 800), (2, 600)]


def test_billed_tokens_and_estimates_are_recorded_separately(tmp_path, factory) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 50)])], factory, FakeEmbedder())
    summary = result.workspaces["ws"]
    assert summary.estimated_tokens == 50 and summary.billed_tokens == 50 and summary.chunks == 1


def test_the_same_document_name_can_be_stored_in_two_workspaces(tmp_path, factory) -> None:
    first = make_doc(tmp_path, "same", [words(0, 10)], workspace="w1")
    docs = [first, CorpusDocument("w2", "same", first.path)]
    run(docs, factory, FakeEmbedder())
    assert counts(factory) == (2, 2)


# --- dry run ------------------------------------------------------------------------------


def test_a_dry_run_counts_everything_and_touches_nothing(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 900)]), make_doc(tmp_path, "b", [words(0, 20)])]
    result = run(docs, factory, ForbiddenEmbedder(), dry_run=True)
    summary = result.workspaces["ws"]
    assert (summary.to_embed, summary.chunks, summary.estimated_tokens) == (2, 3, 900 + 100 + 20)
    assert summary.billed_tokens == 0 and summary.stored_now == 0
    assert counts(factory) == (0, 0)


def test_a_dry_run_needs_no_embedder(tmp_path, factory) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 10)])], factory, None, dry_run=True)
    assert result.ok


def test_a_real_run_without_an_embedder_is_refused(tmp_path, factory) -> None:
    with pytest.raises(ValueError):
        run([make_doc(tmp_path, "a", [words(0, 5)])], factory, None)


# --- skipping what is already stored --------------------------------------------------------


def test_a_second_run_skips_everything_and_spends_nothing(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 40)]), make_doc(tmp_path, "b", [words(0, 40)])]
    run(docs, factory, FakeEmbedder())
    before = counts(factory)

    second = run(docs, factory, ForbiddenEmbedder())
    assert second.ok and second.workspaces["ws"].already_stored == 2
    assert second.workspaces["ws"].to_embed == 0 and second.workspaces["ws"].billed_tokens == 0
    assert counts(factory) == before


def test_only_the_new_document_is_embedded(tmp_path, factory) -> None:
    a = make_doc(tmp_path, "a", [words(0, 40)])
    run([a], factory, FakeEmbedder())
    embedder = FakeEmbedder()
    result = run([a, make_doc(tmp_path, "b", [words(0, 25)])], factory, embedder)
    assert result.workspaces["ws"].already_stored == 1 and result.workspaces["ws"].stored_now == 1
    assert sum(len(r) for r in embedder.requests) == 1
    assert counts(factory) == (2, 2)


def test_a_dry_run_skips_stored_documents_too(tmp_path, factory) -> None:
    a = make_doc(tmp_path, "a", [words(0, 40)])
    run([a], factory, FakeEmbedder())
    result = run([a], factory, None, dry_run=True)
    assert result.workspaces["ws"].already_stored == 1 and result.workspaces["ws"].chunks == 0


def test_a_file_that_changed_is_reported_and_never_overwritten(tmp_path, factory) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 40)])
    run([doc], factory, FakeEmbedder())
    write_pdf(doc.path, [words(0, 99)])  # same name, different content

    result = run([doc], factory, ForbiddenEmbedder())
    assert result.workspaces["ws"].changed == ["a"]
    assert result.workspaces["ws"].to_embed == 0
    with factory() as s:
        assert s.scalar(select(Chunk.token_count)) == 40  # the stored copy is untouched


def test_a_document_row_without_vectors_for_this_model_is_embedded(tmp_path, factory) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 40)])
    run([doc], factory, FakeEmbedder(model="model-one"), model="model-one")
    plan = plan_documents([doc], factory, "model-two")
    assert plan[0].state == "pending"
    run([doc], factory, FakeEmbedder(model="model-two"), model="model-two")
    assert counts(factory) == (1, 2)  # one document, one vector set per model


# --- problems ------------------------------------------------------------------------------


def test_a_missing_file_is_reported(tmp_path, factory) -> None:
    gone = CorpusDocument("ws", "gone", tmp_path / "gone.pdf")
    result = run([gone], factory, FakeEmbedder())
    assert result.workspaces["ws"].missing == ["gone"] and not result.ok


def test_a_pdf_without_text_is_rejected_as_scanned(tmp_path, factory) -> None:
    blank = make_doc(tmp_path, "blank", ["", ""])
    result = run([blank], factory, ForbiddenEmbedder())
    [(name, reason)] = result.workspaces["ws"].failed
    assert name == "blank" and reason.startswith("looks scanned: 2 of 2 pages have no text layer")
    assert counts(factory) == (0, 0) and not result.ok


def test_one_bad_document_does_not_stop_the_others(tmp_path, factory) -> None:
    locked = CorpusDocument(
        "ws", "locked", write_encrypted_pdf(tmp_path / "locked.pdf", ["x"], user_password="pw")
    )
    good = make_doc(tmp_path, "good", [words(0, 30)])
    result = run([locked, good], factory, FakeEmbedder())
    assert result.workspaces["ws"].stored_now == 1
    assert result.workspaces["ws"].failed[0][0] == "locked"
    assert counts(factory) == (1, 1)


def test_an_embedding_error_stops_the_run_and_stores_nothing_for_that_document(
    tmp_path, factory
) -> None:
    first = make_doc(tmp_path, "first", [words(0, 30)])
    embedder = FakeEmbedder()
    run([first], factory, embedder)
    second = make_doc(tmp_path, "second", [words(30, 30)])
    broken = FakeEmbedder(error=EmbeddingError("embedding request failed: APIError (status 500)"))

    result = run([first, second], factory, broken)
    assert "status 500" in result.stopped_because and not result.ok
    assert counts(factory) == (1, 1)  # the first stays, the second was never stored


def test_a_storing_failure_leaves_no_half_document(tmp_path, factory) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 2000)])  # 3 chunks
    prepared = ingest_module.prepare_document(doc, WordEncoder())
    with pytest.raises(ValueError):  # only 2 vectors for 3 chunks
        store_document(factory, prepared, [[0.0] * EMBEDDING_DIMENSIONS] * 2, EMBEDDING_MODEL)
    assert counts(factory) == (0, 0)


# --- the cost cap --------------------------------------------------------------------------


def test_the_cap_stops_a_run_before_the_first_request_that_would_pass_it(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, "big", [words(0, 3000)])]
    embedder = FakeEmbedder()
    result = run(docs, factory, embedder, max_cost_usd=0.00001)  # 3,600 tokens cost $0.000072
    assert "cost cap" in result.stopped_because
    assert embedder.requests == [] and counts(factory) == (0, 0)


def test_the_cap_lets_small_documents_through_and_stops_at_the_big_one(tmp_path, factory) -> None:
    small = make_doc(tmp_path, "small", [words(0, 100)])  # 100 tokens = $0.000002
    big = make_doc(tmp_path, "big", [words(0, 3000)])
    result = run([small, big], factory, FakeEmbedder(), max_cost_usd=0.00001)
    assert result.workspaces["ws"].stored_now == 1 and "cost cap" in result.stopped_because
    assert counts(factory) == (1, 1)


def test_a_stopped_run_can_be_continued_with_a_higher_cap(tmp_path, factory) -> None:
    small = make_doc(tmp_path, "small", [words(0, 100)])
    big = make_doc(tmp_path, "big", [words(0, 3000)])
    run([small, big], factory, FakeEmbedder(), max_cost_usd=0.00001)

    embedder = FakeEmbedder()
    result = run([small, big], factory, embedder, max_cost_usd=1.0)
    assert result.ok and result.workspaces["ws"].already_stored == 1
    assert counts(factory)[0] == 2
    assert sum(len(r) for r in embedder.requests) == 5  # only the big document's 5 chunks


def test_limit_docs_processes_only_that_many(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, f"d{i}", [words(0, 10)]) for i in range(4)]
    result = run(docs, factory, FakeEmbedder(), limit_docs=2)
    assert result.workspaces["ws"].stored_now == 2 and counts(factory) == (2, 2)


# --- worker processes ----------------------------------------------------------------------


def test_documents_can_be_prepared_in_several_processes(tmp_path, factory) -> None:
    try:
        TiktokenEncoder()
    except Exception:
        pytest.skip("tokenizer data could not be loaded")
    docs = [make_doc(tmp_path, f"d{i}", ["Some ordinary words on this page."]) for i in range(3)]
    result = ingest(
        docs, session_factory=factory, embedder=FakeEmbedder(), dry_run=False, workers=2
    )
    assert result.ok and result.workspaces["ws"].stored_now == 3 and counts(factory) == (3, 3)


# --- what gets printed ---------------------------------------------------------------------


def test_the_report_has_counts_and_names_but_never_page_text(
    tmp_path, factory, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "SECRETPAGETEXT"
    docs = [
        make_doc(tmp_path, "good", [f"{secret} one two"]),
        make_doc(tmp_path, "blank", [""]),
        CorpusDocument("ws", "gone", tmp_path / "gone.pdf"),
    ]
    result = run(docs, factory, None, dry_run=True)
    print_result(result, dry_run=True, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert secret not in out
    assert "failed: ws/blank: looks scanned: 1 of 1 pages have no text layer" in out
    assert "PDF not found: ws/gone" in out and "TOTAL" in out and "cost cap: $0.40" in out


def test_a_real_run_report_shows_actual_billed_cost(tmp_path, factory, capsys) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 50)])], factory, FakeEmbedder())
    print_result(result, dry_run=False, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "billed tokens: 50" in out and "actual cost: $0.0000" in out


# --- the command ---------------------------------------------------------------------------


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, engine, tmp_path):
    """Run main() against the throwaway database, with three tiny documents and no network."""
    docs = [make_doc(tmp_path, f"d{i}", [words(0, 40)]) for i in range(3)]
    built: list[str] = []
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))

    class RecordingEmbedder(FakeEmbedder):
        def __init__(self, key) -> None:
            super().__init__()
            built.append("built")

    monkeypatch.setattr(ingest_module, "make_engine", lambda: engine)
    monkeypatch.setattr(ingest_module, "load_corpus", lambda workspaces: docs)
    monkeypatch.setattr(ingest_module, "TiktokenEncoder", WordEncoder)
    monkeypatch.setattr(ingest_module, "OpenAIEmbedder", RecordingEmbedder)
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)
    return SimpleNamespace(built=built, monkeypatch=monkeypatch)


def test_a_real_run_is_refused_without_yes(command, factory, capsys) -> None:
    assert main(["--workers", "1"]) == 2
    assert "--yes" in capsys.readouterr().out
    assert command.built == [] and counts(factory) == (0, 0)  # no embedder was even created


def test_the_command_dry_run_prints_the_plan_and_stores_nothing(command, factory, capsys) -> None:
    assert main(["--dry-run", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing is embedded, nothing is stored, nothing is spent" in out
    assert "TOTAL" in out and command.built == [] and counts(factory) == (0, 0)


def test_the_command_with_yes_stores_everything_then_skips_on_the_next_run(
    command, factory, capsys
) -> None:
    assert main(["--yes", "--workers", "1"]) == 0
    assert counts(factory) == (3, 3)
    assert main(["--yes", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "3 already stored" in out and counts(factory) == (3, 3)


def test_the_command_needs_the_openai_key(command, capsys) -> None:
    no_key = Settings(_env_file=None, openai_api_key=None)
    command.monkeypatch.setattr(ingest_module, "get_settings", lambda: no_key)
    assert main(["--yes", "--workers", "1"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_a_bad_cost_cap_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["--dry-run", "--max-cost-usd", "0"])


def test_the_command_reports_an_unreachable_database_without_the_message(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from sqlalchemy import create_engine

    monkeypatch.setattr(
        ingest_module,
        "make_engine",
        lambda: create_engine(
            "postgresql+psycopg://nobody:SECRETPW@127.0.0.1:1/none",
            connect_args={"connect_timeout": 1},  # do not wait for Windows to give up
        ),
    )
    assert main(["--dry-run"]) == 2
    out = capsys.readouterr().out
    assert "cannot reach the database" in out and "SECRETPW" not in out


# --- checking chunks before paying for them ------------------------------------------------


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("An ordinary sentence. It has £ and ﬁ and 日本語.", None),
        ("a NUL\x00 inside", "NUL character"),
        ("lone surrogate \ud800 inside", "character that cannot be encoded"),
    ],
)
def test_storable_problem_names_what_the_database_would_refuse(text, problem) -> None:
    assert storable_problem(text) == problem


# A character Postgres cannot take that cleaning leaves in place (a lone surrogate cannot be
# encoded). NULs no longer reach this check: cleaning removes them first, after every parser.
UNSTORABLE = "\ud800"
UNSTORABLE_PAGE = f"some words {UNSTORABLE} and more words here"


def patch_extraction(monkeypatch: pytest.MonkeyPatch, page_text: str) -> None:
    """Make every PDF read as one page with this text (a real PDF cannot carry it easily)."""
    monkeypatch.setattr(
        pdf_text,
        "extract_pdf",
        lambda path: ParsedDocument(pages=[PageText(page=1, text=page_text)], encrypted=False),
    )


def test_an_unstorable_chunk_stops_the_document_before_any_money_is_spent(
    tmp_path, factory, monkeypatch
) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 10)])
    patch_extraction(monkeypatch, UNSTORABLE_PAGE)
    result = run([doc], factory, ForbiddenEmbedder())  # an embedding request would raise

    summary = result.workspaces["ws"]
    assert summary.billed_tokens == 0 and summary.stored_now == 0
    assert summary.failed[0][0] == "a" and "cannot be stored" in summary.failed[0][1]
    assert counts(factory) == (0, 0)


def test_a_dry_run_reports_documents_that_could_not_be_stored(
    tmp_path, factory, monkeypatch
) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 10)])
    patch_extraction(monkeypatch, UNSTORABLE_PAGE)
    result = run([doc], factory, None, dry_run=True)
    assert "cannot be stored" in result.workspaces["ws"].failed[0][1]
    assert not result.ok


def test_one_unstorable_document_does_not_stop_the_others(tmp_path, factory, monkeypatch) -> None:
    bad = make_doc(tmp_path, "bad", [words(0, 10)])
    good = make_doc(tmp_path, "good", [words(0, 10)])
    real_extract = pdf_text.extract_pdf

    def extract(path):
        if path.name == "bad.pdf":
            return ParsedDocument(pages=[PageText(page=1, text=UNSTORABLE_PAGE)], encrypted=False)
        return real_extract(path)

    monkeypatch.setattr(pdf_text, "extract_pdf", extract)
    result = run([bad, good], factory, FakeEmbedder())
    assert result.workspaces["ws"].stored_now == 1
    assert [name for name, _ in result.workspaces["ws"].failed] == ["bad"]


# --- spend is counted the moment the embedding comes back ----------------------------------


def fail_storing(monkeypatch: pytest.MonkeyPatch, document: str) -> None:
    real_store = ingest_module.store_document

    def store(session_factory, prepared, vectors, model):
        if prepared.name == document:
            raise RuntimeError("SECRET-DETAIL the database said no")
        return real_store(session_factory, prepared, vectors, model)

    monkeypatch.setattr(ingest_module, "store_document", store)


def test_money_spent_on_a_document_that_could_not_be_stored_is_counted(
    tmp_path, factory, monkeypatch, capsys
) -> None:
    fail_storing(monkeypatch, "a")
    docs = [make_doc(tmp_path, "a", [words(0, 100)]), make_doc(tmp_path, "b", [words(0, 50)])]
    result = run(docs, factory, FakeEmbedder())

    summary = result.workspaces["ws"]
    assert summary.billed_tokens == 150  # both documents were paid for
    assert summary.wasted_tokens == 100  # but only "b" bought something we can use
    assert summary.stored_now == 1 and counts(factory) == (1, 1)
    name, reason = summary.failed[0]
    assert name == "a" and "embedded but not stored" in reason and "cost counted" in reason
    assert "SECRET-DETAIL" not in reason  # only the kind of error is reported

    print_result(result, dry_run=False, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "billed tokens: 150" in out and "wasted (paid for, but nothing stored): 100" in out
    assert "SECRET-DETAIL" not in out


def test_wasted_spend_counts_toward_the_cost_cap(tmp_path, factory, monkeypatch) -> None:
    fail_storing(monkeypatch, "a")
    docs = [make_doc(tmp_path, "a", [words(0, 100)]), make_doc(tmp_path, "b", [words(100, 100)])]
    embedder = FakeEmbedder()
    # The cap allows 150 tokens. Document "a" uses 100 of them, even though it is not stored,
    # so document "b" (another 100) must be refused. If wasted spend were ignored it would run.
    result = run(docs, factory, embedder, max_cost_usd=cost_usd(150))
    assert "cost cap" in result.stopped_because
    assert sum(len(r) for r in embedder.requests) == 1  # only "a" was ever sent
    assert result.workspaces["ws"].billed_tokens == 100
    assert counts(factory) == (0, 0)


def test_spend_before_a_mid_document_failure_is_counted(tmp_path, factory, monkeypatch) -> None:
    def embed_then_fail(*args, **kwargs):
        error = EmbeddingError("embedding request failed: ApiError (status 500)")
        error.billed_tokens = 500  # two requests succeeded before the third failed
        raise error

    monkeypatch.setattr(ingest_module, "embed_texts", embed_then_fail)
    result = run([make_doc(tmp_path, "a", [words(0, 100)])], factory, FakeEmbedder())
    summary = result.workspaces["ws"]
    assert summary.billed_tokens == 500 and summary.wasted_tokens == 500
    assert "status 500" in result.stopped_because and counts(factory) == (0, 0)


def test_an_unexpected_error_while_embedding_fails_that_document_only(
    tmp_path, factory, monkeypatch
) -> None:
    real_embed = ingest_module.embed_texts
    calls = []

    def flaky(embedder, texts, counts_, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("SECRET-DETAIL something odd")
        return real_embed(embedder, texts, counts_, **kwargs)

    monkeypatch.setattr(ingest_module, "embed_texts", flaky)
    docs = [make_doc(tmp_path, "a", [words(0, 10)]), make_doc(tmp_path, "b", [words(0, 10)])]
    result = run(docs, factory, FakeEmbedder())
    summary = result.workspaces["ws"]
    assert summary.failed == [("a", "could not embed: ValueError")]
    assert summary.stored_now == 1 and result.stopped_because is None


# --- the documents that used to fail now store ---------------------------------------------


class NulReader:
    """Stands in for pypdf's reader and returns text with NULs, as the five filings did."""

    is_encrypted = False

    def __init__(self, path) -> None:
        texts = ["FORM 10-K \x00 ANNUAL effec\x00ve January", "wri\x00ng (includ\x00ing)"]
        self.pages = [SimpleNamespace(extract_text=lambda t=t: t) for t in texts]


def test_a_document_whose_text_contains_nuls_is_now_stored(
    tmp_path, factory, monkeypatch, capsys
) -> None:
    doc = make_doc(tmp_path, "amex_like", [words(0, 5)])  # a real file, for its hash
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)

    result = run([doc], factory, FakeEmbedder())
    summary = result.workspaces["ws"]
    assert result.ok and summary.stored_now == 1 and not summary.failed
    assert summary.wasted_tokens == 0

    with factory() as s:
        stored = s.scalar(select(Chunk.text))
    assert "\x00" not in stored
    assert "effecve" in stored and "wring" in stored  # joined, not repaired: the known limitation


def test_the_same_document_used_to_be_refused_by_the_database(
    tmp_path, factory, monkeypatch
) -> None:
    """Documents the cause: without the cleanup, the text reaches Postgres with its NULs."""
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)
    monkeypatch.setattr(parsers, "remove_nul_characters", lambda text: text)  # undo the fix
    doc = make_doc(tmp_path, "amex_like", [words(0, 5)])
    result = run([doc], factory, ForbiddenEmbedder())  # caught before any embedding is paid for
    assert "cannot be stored" in result.workspaces["ws"].failed[0][1]
    assert counts(factory) == (0, 0)


# --- text counts, flags and the parser interface -------------------------------------------


def test_the_text_counts_are_stored_with_the_document(tmp_path, factory, monkeypatch) -> None:
    doc = make_doc(tmp_path, "amex_like", [words(0, 5)])
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)
    run([doc], factory, FakeEmbedder())

    raw = NulReader(None).pages
    parsed = sum(len(p.extract_text()) for p in raw)
    with factory() as s:
        stored = s.scalar(select(Document))
    assert stored.characters_removed == 4  # the four NULs, no more
    assert stored.characters_parsed == parsed
    assert stored.pages_without_text == 1  # page 2 has 18 visible characters


def test_a_flagged_document_is_stored_and_named_in_the_report(
    tmp_path, factory, monkeypatch, capsys
) -> None:
    doc = make_doc(tmp_path, "amex_like", [words(0, 5)])
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)  # 4 NULs in 51 characters: flagged
    result = run([doc], factory, FakeEmbedder())
    summary = result.workspaces["ws"]
    assert summary.stored_now == 1 and result.ok  # a flag is a warning, not a failure
    assert [name for name, _ in summary.flagged] == ["amex_like"]

    print_result(result, dry_run=False, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "flagged (stored, but check it): ws/amex_like: cleaning removed 4 of" in out
    assert "above the 0.01% limit" in out
    assert "effec" not in out and "FORM" not in out  # counts only, never page text


def test_a_clean_document_is_not_flagged(tmp_path, factory) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 30)])], factory, FakeEmbedder())
    assert result.workspaces["ws"].flagged == []
    with factory() as s:
        stored = s.scalar(select(Document))
    assert (stored.characters_removed, stored.pages_without_text) == (0, 0)


def test_the_progress_line_mentions_pages_without_text(tmp_path, factory) -> None:
    lines: list[str] = []
    doc = make_doc(tmp_path, "a", [words(0, 30), "", words(30, 30)])
    run([doc], factory, None, dry_run=True, progress=lines.append)
    assert any(line.endswith("; 1 pages without text") for line in lines)


class FakeParser:
    """Any parser can be passed in. This one reads every file as two pages of numbered words."""

    name = "fake-parser 0.1"

    def parse(self, path):
        pages = [PageText(page=1, text=words(0, 20)), PageText(page=2, text=words(20, 20))]
        return ParsedDocument(pages=pages)


def test_another_parser_can_be_used_and_its_name_is_stored(tmp_path, factory) -> None:
    result = run([make_doc(tmp_path, "a", [""])], factory, FakeEmbedder(), parser=FakeParser())
    assert result.ok
    with factory() as s:
        stored = s.scalar(select(Document))
        chunk = s.scalar(select(Chunk))
    assert stored.parser == "fake-parser 0.1" and stored.page_count == 2
    assert chunk.pages == [1, 2] and chunk.token_count == 40


# --- another way of cutting the text -------------------------------------------------------


def test_another_chunker_can_be_used_and_it_decides_what_is_stored(tmp_path, factory) -> None:
    from src.ingestion.chunking import Chunk as TextChunk

    def two_chunks(pages, encoder):
        return [
            TextChunk(0, "custom one", 2, (1,), ("Section",)),
            TextChunk(1, "custom two", 2, (1, 2)),
        ]

    doc = make_doc(tmp_path, "a", [words(0, 30), words(30, 30)])
    result = run([doc], factory, FakeEmbedder(), chunker=two_chunks)
    assert result.ok and result.workspaces["ws"].stored_now == 1
    with factory() as s:
        rows = s.execute(
            select(Chunk.chunk_index, Chunk.text, Chunk.pages).order_by(Chunk.chunk_index)
        ).all()
    assert [tuple(r) for r in rows] == [(0, "custom one", [1]), (1, "custom two", [1, 2])]


def test_a_dry_run_counts_the_tokens_of_the_other_chunker(tmp_path, factory) -> None:
    from src.ingestion.chunking import Chunk as TextChunk

    def one_chunk(pages, encoder):
        return [TextChunk(0, "four words in total", 4, (1,))]

    doc = make_doc(tmp_path, "a", [words(0, 30)])
    result = run([doc], factory, None, dry_run=True, chunker=one_chunk)
    summary = result.workspaces["ws"]
    assert (summary.chunks, summary.estimated_tokens) == (1, 4)


def test_without_a_chunker_the_fixed_size_chunks_are_still_used(tmp_path, factory) -> None:
    run([make_doc(tmp_path, "long", [words(0, 2000)])], factory, FakeEmbedder())
    with factory() as s:
        counts_ = s.execute(select(Chunk.token_count).order_by(Chunk.chunk_index)).scalars().all()
    assert counts_ == [800, 800, 600]  # the 800-token windows with 100 overlap, as before


# --- the embedding cache -------------------------------------------------------------------


def stored_vectors(factory) -> list[list[float]]:
    with factory() as s:
        rows = s.scalars(select(Chunk.embedding).order_by(Chunk.document_id, Chunk.chunk_index))
        return [[float(x) for x in v] for v in rows]


def forget_documents(factory) -> None:
    """Delete every document (and its chunks) but keep the cached vectors."""
    with factory() as s, s.begin():
        s.execute(text("DELETE FROM documents"))


def cache_row_count(factory) -> int:
    with factory() as s:
        return s.scalar(text("SELECT count(*) FROM embedding_cache"))


def test_a_real_run_fills_the_cache_with_one_row_per_distinct_chunk(tmp_path, factory) -> None:
    run([make_doc(tmp_path, "a", [words(0, 2000)])], factory, FakeEmbedder())  # 3 chunks
    assert cache_row_count(factory) == 3


def test_a_document_embedded_but_not_stored_costs_nothing_the_second_time(
    tmp_path, factory, monkeypatch
) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 100)])
    real_store = ingest_module.store_document
    monkeypatch.setattr(ingest_module, "store_document", lambda *args: 1 / 0)
    first = run([doc], factory, FakeEmbedder())
    assert first.workspaces["ws"].billed_tokens == 100 and counts(factory) == (0, 0)

    monkeypatch.setattr(ingest_module, "store_document", real_store)
    embedder = FakeEmbedder()
    second = run([doc], factory, embedder)
    assert embedder.requests == []  # the vectors were paid for in the first run
    summary = second.workspaces["ws"]
    assert summary.billed_tokens == 0 and summary.stored_now == 1
    assert summary.reused_chunks == 1 and summary.saved_tokens == 100
    assert counts(factory) == (1, 1)


def test_when_everything_is_cached_even_a_tiny_cost_cap_is_not_reached(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 2000)]), make_doc(tmp_path, "b", [words(0, 50)])]
    run(docs, factory, FakeEmbedder())
    before = stored_vectors(factory)
    forget_documents(factory)

    result = run(docs, factory, ForbiddenEmbedder(), max_cost_usd=1e-12)
    assert result.ok and result.stopped_because is None
    assert result.workspaces["ws"].billed_tokens == 0 and counts(factory) == (2, 4)
    assert stored_vectors(factory) == before  # the same vectors, on the same chunks


def test_a_run_stopped_by_the_cap_keeps_paid_vectors_for_the_next_run(tmp_path, factory) -> None:
    small = make_doc(tmp_path, "small", [words(0, 100)])
    big = make_doc(tmp_path, "big", [words(0, 3000)])
    first = run([small, big], factory, FakeEmbedder(), max_cost_usd=0.00001)
    assert "cost cap" in first.stopped_because
    assert cache_row_count(factory) == 1  # only "small" was ever sent

    embedder = FakeEmbedder()
    run([small, big], factory, embedder, max_cost_usd=1.0)
    assert sum(len(r) for r in embedder.requests) == 5  # only the big document chunks


def test_a_failed_request_keeps_the_earlier_documents_vectors(tmp_path, factory) -> None:
    first = make_doc(tmp_path, "first", [words(0, 30)])
    second = make_doc(tmp_path, "second", [words(30, 30)])
    broken = FakeEmbedder(error=EmbeddingError("embedding request failed: APIError (status 500)"))
    run([first], factory, FakeEmbedder())
    forget_documents(factory)
    result = run([first, second], factory, broken)
    assert "status 500" in result.stopped_because
    assert broken.requests == [[words(30, 30)]]  # "first" came from the cache; only "second" sent
    assert counts(factory) == (1, 1)


def test_the_same_text_in_another_workspace_is_embedded_again(tmp_path, factory) -> None:
    run([make_doc(tmp_path, "a", [words(0, 40)], workspace="ws1")], factory, FakeEmbedder())
    embedder = FakeEmbedder()
    run([make_doc(tmp_path, "a", [words(0, 40)], workspace="ws2")], factory, embedder)
    assert sum(len(r) for r in embedder.requests) == 1
    assert cache_row_count(factory) == 2


def test_a_text_repeated_in_two_documents_of_one_workspace_is_sent_once(tmp_path, factory) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 40)]), make_doc(tmp_path, "b", [words(0, 40)])]
    embedder = FakeEmbedder()
    result = run(docs, factory, embedder)
    assert sum(len(r) for r in embedder.requests) == 1
    summary = result.workspaces["ws"]
    assert summary.billed_tokens == 40 and summary.reused_chunks == 1 and summary.saved_tokens == 40
    assert counts(factory) == (2, 2)


def test_a_dry_run_reads_the_cache_and_writes_nothing(tmp_path, factory, capsys) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 2000)]), make_doc(tmp_path, "b", [words(0, 50)])]
    run([docs[0]], factory, FakeEmbedder())  # document a: 3 chunks, 2,200 tokens
    rows_before = cache_row_count(factory)
    forget_documents(factory)

    result = run(docs, factory, None, dry_run=True)
    summary = result.workspaces["ws"]
    assert summary.chunks == 4 and summary.reused_chunks == 3  # the three chunks of a are cached
    assert summary.saved_tokens == 2200 and summary.billed_tokens == 0
    assert cache_row_count(factory) == rows_before and counts(factory) == (0, 0)

    print_result(result, dry_run=True, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "embedding cache: 3 of 4 chunks reused, 1 to send" in out
    assert "tokens saved by the cache: 2,200" in out and "still to send: 50 tokens" in out


def test_an_empty_cache_dry_run_estimates_the_full_cost(tmp_path, factory, capsys) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 50)])], factory, None, dry_run=True)
    summary = result.workspaces["ws"]
    assert summary.reused_chunks == 0 and summary.saved_tokens == 0
    print_result(result, dry_run=True, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "embedding cache: 0 of 1 chunks reused, 1 to send" in out
    assert "tokens saved by the cache: 0" in out and "still to send: 50 tokens" in out


def test_a_real_run_report_shows_the_cache_lines(tmp_path, factory, capsys) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 50)])
    run([doc], factory, FakeEmbedder())
    forget_documents(factory)
    result = run([doc], factory, ForbiddenEmbedder())
    print_result(result, dry_run=False, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "embedding cache: 1 of 1 chunks reused, 0 to send" in out
    assert "tokens saved by the cache: 50" in out and "billed tokens: 0" in out


def test_a_cache_that_cannot_be_written_is_reported_but_the_document_is_stored(
    tmp_path, factory, monkeypatch, capsys
) -> None:
    broken = EmbeddingCache(factory)

    def refuse(*args, **kwargs):
        raise RuntimeError("SECRET-DETAIL the database said no")

    monkeypatch.setattr(broken, "store", refuse)
    result = run(
        [make_doc(tmp_path, "a", [words(0, 40)])], factory, FakeEmbedder(), embedding_cache=broken
    )
    assert result.ok and counts(factory) == (1, 1)
    assert result.workspaces["ws"].cache_write_failures == 1
    print_result(result, dry_run=False, max_cost_usd=0.4)
    out = capsys.readouterr().out
    assert "WARNING: 1 requests could not be saved to the cache" in out
    assert "SECRET-DETAIL" not in out


def test_an_embedder_for_another_model_than_the_one_stored_is_refused(tmp_path, factory) -> None:
    doc = make_doc(tmp_path, "a", [words(0, 40)])
    result = run([doc], factory, FakeEmbedder(model="model-b"), model="model-a")
    summary = result.workspaces["ws"]
    assert summary.failed == [("a", "could not embed: ValueError")]
    assert counts(factory) == (0, 0) and cache_row_count(factory) == 0


def test_the_command_says_so_when_the_cache_table_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    with temporary_database(migrate=False) as url:
        alembic_command.upgrade(alembic_config(url), "0002")  # a database from before this step
        old_engine = make_engine(url)
        try:
            monkeypatch.setattr(ingest_module, "make_engine", lambda: old_engine)
            assert main(["--dry-run"]) == 2
        finally:
            old_engine.dispose()
    assert "embedding cache table is missing" in capsys.readouterr().out


# --- how the report shows money ------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "shown"),
    [
        (0, "$0.00"),
        (0.4, "$0.40"),
        (0.01, "$0.01"),
        (0.001, "$0.001"),
        (0.0018, "$0.0018"),
        (0.00005, "$0.00005"),
        (0.00001, "$0.00001"),
        (1e-12, "$1e-12"),
        (12, "$12.00"),
    ],
)
def test_money_is_shown_with_two_to_four_decimals_and_never_as_zero(amount, shown) -> None:
    assert dollars(amount) == shown


def test_est_cost_is_what_is_still_to_be_sent_and_the_saving_shows_at_full_price(capsys) -> None:
    summary = WorkspaceSummary(
        "ws", documents=1, to_embed=1, chunks=10, estimated_tokens=1_000_000, saved_tokens=750_000
    )
    print_result(IngestResult({"ws": summary}), dry_run=True, max_cost_usd=0.4)
    lines = capsys.readouterr().out.splitlines()
    row = next(line for line in lines if line.startswith("ws "))
    assert row.split()[-2:] == ["1,000,000", "$0.0050"]  # 250,000 tokens still to send
    saved = next(line for line in lines if line.startswith("tokens saved by the cache"))
    assert "750,000 ($0.0150)" in saved  # the saving is at full price
    assert "still to send: 250,000 tokens ($0.0050)" in saved


def test_without_a_cache_the_est_cost_is_the_full_price(capsys) -> None:
    summary = WorkspaceSummary("ws", documents=1, to_embed=1, chunks=10, estimated_tokens=1_000_000)
    print_result(IngestResult({"ws": summary}), dry_run=True, max_cost_usd=0.4)
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("ws "))
    assert row.split()[-1] == "$0.0200"


def test_a_small_cost_cap_is_not_shown_as_zero(tmp_path, factory, capsys) -> None:
    result = run([make_doc(tmp_path, "a", [words(0, 50)])], factory, None, dry_run=True)
    print_result(result, dry_run=True, max_cost_usd=0.001)
    assert "cost cap: $0.001" in capsys.readouterr().out

    big = make_doc(tmp_path, "big", [words(0, 3000)])
    stopped = run([big], factory, FakeEmbedder(), max_cost_usd=0.00001)
    assert "pass the $0.00001 cost cap" in stopped.stopped_because


# --- other file types: markdown, plain text, HTML and DOCX ----------------------------------

MARKDOWN = "# Report\n\nIntro words here.\n\n## Results\n\nFinding words here."


def make_file(
    tmp_path: Path, filename: str, content: str | bytes, *, workspace: str = "ws"
) -> CorpusDocument:
    path = tmp_path / filename
    path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
    return CorpusDocument(workspace=workspace, document=filename, path=path)


def make_docx_file(tmp_path: Path, filename: str = "plan.docx", *, workspace: str = "ws"):
    document = docx.Document()
    document.add_heading("Annual plan", level=1)
    document.add_paragraph("Intro words for the plan.")
    document.add_heading("Results", level=2)
    document.add_paragraph("Finding words for the plan.")
    path = tmp_path / filename
    document.save(path)
    return CorpusDocument(workspace=workspace, document=filename, path=path)


def other_formats(tmp_path: Path, workspace: str = "ws") -> list[CorpusDocument]:
    return [
        make_file(tmp_path, "notes.md", MARKDOWN, workspace=workspace),
        make_file(tmp_path, "page.html", FULL_PAGE, workspace=workspace),
        make_docx_file(tmp_path, workspace=workspace),
        make_file(tmp_path, "plain.txt", words(0, 30), workspace=workspace),
    ]


def stored_chunks(factory, name: str) -> list[Chunk]:
    with factory() as s:
        return list(
            s.scalars(
                select(Chunk)
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.name == name)
                .order_by(Chunk.chunk_index)
            )
        )


def stored_document(factory, name: str) -> Document:
    with factory() as s:
        return s.scalar(select(Document).where(Document.name == name))


def chunk_facts(factory) -> list[tuple]:
    """Everything stored per chunk except the vector, in a fixed order."""
    with factory() as s:
        rows = s.execute(
            select(Document.name, Chunk.chunk_index, Chunk.pages, Chunk.section, Chunk.token_count)
            .join(Document, Document.id == Chunk.document_id)
            .order_by(Document.name, Chunk.chunk_index)
        )
        return [tuple(r) for r in rows]


def test_each_format_is_stored_with_its_source_format_reader_and_one_page(
    tmp_path, factory
) -> None:
    result = run(other_formats(tmp_path), factory, FakeEmbedder())
    assert result.ok and result.workspaces["ws"].stored_now == 4

    expected = {
        "notes.md": ("markdown", MarkdownParser.name),
        "page.html": ("html", HtmlParser.name),
        "plan.docx": ("docx", DocxParser.name),
        "plain.txt": ("text", TextParser.name),
    }
    for name, (source_format, parser_name) in expected.items():
        document = stored_document(factory, name)
        assert document.source_format == source_format and document.parser == parser_name
        assert document.page_count == 1 and document.workspace_id == "ws"
        assert all(chunk.pages == [1] for chunk in stored_chunks(factory, name))


def test_chunks_of_markdown_and_docx_are_stored_with_their_section_paths(tmp_path, factory) -> None:
    run(other_formats(tmp_path), factory, FakeEmbedder())
    assert [c.section for c in stored_chunks(factory, "notes.md")] == [
        ["Report"],
        ["Report", "Results"],
    ]
    assert [c.section for c in stored_chunks(factory, "plan.docx")] == [
        ["Annual plan"],
        ["Annual plan", "Results"],
    ]


def test_html_chunks_carry_the_heading_path_and_the_table_chunk_is_whole(tmp_path, factory) -> None:
    run(other_formats(tmp_path), factory, FakeEmbedder())
    chunks = stored_chunks(factory, "page.html")
    assert ["Quarterly report", "Results by region"] in [c.section for c in chunks]
    assert ["Quarterly report", "Outlook"] in [c.section for c in chunks]
    table = [c for c in chunks if "| North" in c.text]
    assert len(table) == 1 and "| West" in table[0].text
    assert not any("MENU-" in c.text or "FOOTER-" in c.text for c in chunks)


def test_plain_text_is_stored_without_a_section(tmp_path, factory) -> None:
    run(other_formats(tmp_path), factory, FakeEmbedder())
    chunks = stored_chunks(factory, "plain.txt")
    assert chunks and all(c.section is None for c in chunks)


def test_a_pdf_next_to_other_files_is_stored_exactly_as_before(tmp_path, factory) -> None:
    pdf = make_doc(tmp_path, "a", [words(0, 30), words(30, 30)])
    result = run([pdf, *other_formats(tmp_path)], factory, FakeEmbedder())
    assert result.ok and result.workspaces["ws"].stored_now == 5
    document = stored_document(factory, "a")
    assert (document.source_format, document.parser, document.page_count) == ("pdf", PARSER, 2)
    (chunk,) = stored_chunks(factory, "a")
    assert chunk.pages == [1, 2] and chunk.section is None and chunk.token_count == 60


def test_a_pdf_is_prepared_with_pypdf_fixed_chunks_and_the_pdf_format(tmp_path, factory) -> None:
    prepared = ingest_module.prepare_document(
        make_doc(tmp_path, "a", [words(0, 30)]), WordEncoder()
    )
    assert (prepared.source_format, prepared.parser, prepared.error) == ("pdf", PARSER, None)
    assert all(chunk.section == () for chunk in prepared.chunks)


def test_the_second_run_reuses_the_embedding_cache_for_every_format(tmp_path, factory) -> None:
    docs = other_formats(tmp_path)
    first = run(docs, factory, FakeEmbedder())
    assert first.ok and first.workspaces["ws"].billed_tokens > 0
    before_facts, before_vectors = chunk_facts(factory), stored_vectors(factory)
    forget_documents(factory)

    second = run(docs, factory, ForbiddenEmbedder(), max_cost_usd=1e-12)
    summary = second.workspaces["ws"]
    assert second.ok and summary.billed_tokens == 0 and summary.stored_now == 4
    assert summary.reused_chunks == summary.chunks > 0
    assert chunk_facts(factory) == before_facts  # same chunks, pages and section paths
    assert stored_vectors(factory) == before_vectors


def test_files_that_are_already_stored_are_skipped_whatever_their_format(tmp_path, factory) -> None:
    docs = other_formats(tmp_path)
    run(docs, factory, FakeEmbedder())
    embedder = FakeEmbedder()
    second = run(docs, factory, embedder)
    assert second.workspaces["ws"].already_stored == 4 and embedder.requests == []


def test_a_markdown_file_that_changed_on_disk_is_reported_not_overwritten(
    tmp_path, factory
) -> None:
    (doc,) = [make_file(tmp_path, "notes.md", MARKDOWN)]
    run([doc], factory, FakeEmbedder())
    doc.path.write_text(MARKDOWN + "\n\nA new last paragraph.", encoding="utf-8")
    assert plan_documents([doc], factory, EMBEDDING_MODEL)[0].state == "changed"


def test_search_returns_the_section_and_format_of_ingested_files(tmp_path, factory) -> None:
    run(other_formats(tmp_path), factory, FakeEmbedder())
    with factory() as s:
        row = s.execute(
            select(Chunk.embedding, Chunk.text)
            .join(Document, Document.id == Chunk.document_id)
            .where(Document.name == "plan.docx", Chunk.section == ["Annual plan", "Results"])
        ).one()
        (top, *_) = search(
            s,
            workspace_id="ws",
            query_embedding=[float(x) for x in row.embedding],
            embedding_model=EMBEDDING_MODEL,
            k=3,
        )
    assert (top.document, top.source_format, top.section) == (
        "plan.docx",
        "docx",
        ("Annual plan", "Results"),
    )
    assert top.text == row.text and top.pages == (1,)


def test_a_file_type_that_is_not_supported_fails_alone_and_costs_nothing(tmp_path, factory) -> None:
    docs = [
        make_file(tmp_path, "old.rtf", "{\\rtf1 hello}"),
        make_file(tmp_path, "old.doc", b"\xd0\xcf\x11\xe0 not a docx"),
        make_file(tmp_path, "notes.md", MARKDOWN),
    ]
    embedder = FakeEmbedder()
    result = run(docs, factory, embedder)
    summary = result.workspaces["ws"]
    assert sorted(summary.failed) == [
        ("old.doc", "unsupported file type: .doc"),
        ("old.rtf", "unsupported file type: .rtf"),
    ]
    assert summary.stored_now == 1 and counts(factory) == (1, 2)
    assert all("old" not in text for request in embedder.requests for text in request)


@pytest.mark.parametrize(
    ("filename", "content", "reason"),
    [
        ("empty.md", "", "no extractable text"),
        ("blank.txt", " \n\n ", "no extractable text"),
        ("empty.html", "<html><body></body></html>", "no extractable text"),
        (
            "menu.html",
            "<html><body><a href='/'>Home</a> <a href='/b'>Blog</a></body></html>",
            "links or a menu",
        ),
        ("broken.docx", b"this is not a zip file", "cannot open DOCX"),
        ("front.md", "---\ntitle: Only front matter\n---\n", "front matter"),
    ],
)
def test_a_file_with_nothing_to_embed_fails_before_any_money_is_spent(
    tmp_path, factory, filename, content, reason
) -> None:
    embedder = FakeEmbedder()
    result = run([make_file(tmp_path, filename, content)], factory, embedder)
    ((name, message),) = result.workspaces["ws"].failed
    assert name == filename and reason in message
    assert embedder.requests == [] and counts(factory) == (0, 0)
    assert result.workspaces["ws"].billed_tokens == 0


def test_a_docx_with_only_pictures_says_so(tmp_path, factory) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), (200, 30, 30)).save(buffer, "PNG")
    buffer.seek(0)
    document = docx.Document()
    document.add_picture(buffer)
    path = tmp_path / "scan.docx"
    document.save(path)
    result = run([CorpusDocument("ws", "scan.docx", path)], factory, FakeEmbedder())
    ((_, message),) = result.workspaces["ws"].failed
    assert "only has 1 pictures" in message


def test_a_four_word_note_is_stored_and_not_called_scanned(tmp_path, factory) -> None:
    result = run([make_file(tmp_path, "tiny.md", "Call Sam on Monday.")], factory, FakeEmbedder())
    assert result.ok and result.workspaces["ws"].stored_now == 1
    assert stored_document(factory, "tiny.md").source_format == "markdown"


def test_a_dry_run_counts_other_formats_and_stores_nothing(tmp_path, factory) -> None:
    result = run(other_formats(tmp_path), factory, None, dry_run=True)
    summary = result.workspaces["ws"]
    assert summary.to_embed == 4 and summary.chunks > 4 and summary.estimated_tokens > 0
    assert counts(factory) == (0, 0) and cache_row_count(factory) == 0


def test_ingesting_other_formats_never_opens_a_web_connection(
    tmp_path, factory, monkeypatch
) -> None:
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("ingestion tried to use the network")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    result = run(other_formats(tmp_path), factory, FakeEmbedder())
    assert result.ok


def test_the_command_says_so_when_the_file_format_column_is_missing(monkeypatch, capsys) -> None:
    with temporary_database(migrate=False) as url:
        alembic_command.upgrade(
            alembic_config(url), "0003"
        )  # the cache table exists, 0004 does not
        old_engine = make_engine(url)
        try:
            monkeypatch.setattr(ingest_module, "make_engine", lambda: old_engine)
            assert main(["--dry-run"]) == 2
        finally:
            old_engine.dispose()
    assert "file format column" in capsys.readouterr().out


# --- filling in the text counts of documents stored before they were recorded ---------------------
#
# Documents ingested in Phase 1 have NULL in characters_parsed, characters_removed and
# pages_without_text. --fill-counts reads and cleans each PDF again (no OpenAI, no cost) and
# writes the counts, but only into rows where all three are NULL and only if the file on disk is
# the file that was stored (same SHA-256) and was read by the same parser.

SENTINEL = (999, 5, 1)  # counts that no real read of the test files could produce


def fill(docs, factory, *, dry_run=False, **kwargs):
    return fill_text_counts(docs, session_factory=factory, dry_run=dry_run, workers=1, **kwargs)


def count_columns(factory) -> dict[str, tuple]:
    with factory() as s:
        rows = s.execute(
            select(
                Document.name,
                Document.characters_parsed,
                Document.characters_removed,
                Document.pages_without_text,
            )
        )
        return {name: (parsed, removed, empty) for name, parsed, removed, empty in rows}


def document_rows(factory) -> list[tuple]:
    """Every column of every document, in a fixed order."""
    with factory() as s:
        return [
            tuple(r) for r in s.execute(text("SELECT * FROM documents ORDER BY workspace_id, name"))
        ]


def other_columns(factory) -> list[tuple]:
    """Everything except the three counts."""
    with factory() as s:
        return [
            tuple(r)
            for r in s.execute(
                text(
                    "SELECT id, workspace_id, name, file_sha256, page_count, parser, created_at, "
                    "source_format FROM documents ORDER BY id"
                )
            )
        ]


def forget_counts(factory, where: str = "TRUE") -> None:
    """Make rows look like Phase 1 rows: no counts."""
    with factory() as s, s.begin():
        s.execute(
            text(
                "UPDATE documents SET characters_parsed = NULL, characters_removed = NULL, "
                f"pages_without_text = NULL WHERE {where}"
            )
        )


def set_counts(factory, name: str, counts: tuple) -> None:
    with factory() as s, s.begin():
        s.execute(
            text(
                "UPDATE documents SET characters_parsed = :a, characters_removed = :b, "
                "pages_without_text = :c WHERE name = :n"
            ),
            {"a": counts[0], "b": counts[1], "c": counts[2], "n": name},
        )


@pytest.fixture
def stored_with_nuls(tmp_path, factory, monkeypatch):
    """Two stored documents whose text has NULs, so their counts are not zero, and what the
    ingestion itself recorded for them."""
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)
    docs = [make_doc(tmp_path, "a", [words(0, 5)]), make_doc(tmp_path, "b", [words(0, 9)])]
    run(docs, factory, FakeEmbedder())
    recorded = count_columns(factory)
    assert recorded["a"][1] > 0  # something was removed, so a wrong fill cannot pass by luck
    return SimpleNamespace(docs=docs, recorded=recorded)


def test_missing_counts_are_filled_with_what_ingestion_itself_records(
    factory, stored_with_nuls
) -> None:
    forget_counts(factory)
    result = fill(stored_with_nuls.docs, factory)
    assert [(row.workspace, row.document) for row in result.filled] == [("ws", "a"), ("ws", "b")]
    assert result.skipped == [] and result.already_had == 0
    assert count_columns(factory) == stored_with_nuls.recorded


def test_the_result_carries_the_counts_that_were_written(factory, stored_with_nuls) -> None:
    forget_counts(factory)
    result = fill(stored_with_nuls.docs, factory)
    for row in result.filled:
        recorded = stored_with_nuls.recorded[row.document]
        assert (
            row.report.characters_parsed,
            row.report.characters_removed,
            row.report.pages_without_text,
        ) == recorded


def test_only_the_three_count_columns_are_ever_changed(factory, stored_with_nuls) -> None:
    forget_counts(factory)
    before = other_columns(factory)
    fill(stored_with_nuls.docs, factory)
    assert other_columns(factory) == before


def test_rows_that_already_have_counts_are_never_changed(factory, stored_with_nuls) -> None:
    forget_counts(factory, "name = 'b'")
    set_counts(factory, "a", SENTINEL)
    result = fill(stored_with_nuls.docs, factory)
    counts = count_columns(factory)
    assert counts["a"] == SENTINEL  # untouched, though a fresh read would give other numbers
    assert counts["b"] == stored_with_nuls.recorded["b"]
    assert [row.document for row in result.filled] == ["b"] and result.already_had == 1


def test_a_row_with_only_some_counts_missing_is_left_alone(factory, stored_with_nuls) -> None:
    with factory() as s, s.begin():
        s.execute(text("UPDATE documents SET characters_removed = NULL WHERE name = 'a'"))
    before = document_rows(factory)
    result = fill(stored_with_nuls.docs, factory)
    assert result.filled == [] and result.already_had == 2
    assert document_rows(factory) == before


def test_a_file_that_changed_since_it_was_stored_is_skipped_and_listed(
    tmp_path, factory, stored_with_nuls
) -> None:
    forget_counts(factory)
    changed = stored_with_nuls.docs[0]
    changed.path.write_bytes(changed.path.read_bytes() + b"\n% edited after it was stored")
    result = fill(stored_with_nuls.docs, factory)
    assert [(w, d) for w, d, _ in result.skipped] == [("ws", "a")]
    assert "changed" in result.skipped[0][2]
    assert count_columns(factory)["a"] == (None, None, None)  # still not recorded
    assert count_columns(factory)["b"] == stored_with_nuls.recorded["b"]


def test_a_missing_file_is_skipped_and_listed(factory, stored_with_nuls) -> None:
    forget_counts(factory)
    stored_with_nuls.docs[1].path.unlink()
    result = fill(stored_with_nuls.docs, factory)
    assert [(d, why) for _, d, why in result.skipped] == [("b", "PDF not found")]
    assert count_columns(factory)["b"] == (None, None, None)
    assert [row.document for row in result.filled] == ["a"]


def test_a_document_that_was_never_stored_is_skipped_and_listed(
    tmp_path, factory, stored_with_nuls
) -> None:
    forget_counts(factory)
    stranger = make_doc(tmp_path, "stranger", [words(0, 5)])
    result = fill([*stored_with_nuls.docs, stranger], factory)
    assert [(d, why) for _, d, why in result.skipped] == [
        ("stranger", "not stored in the database")
    ]
    assert len(result.filled) == 2


def test_a_row_stored_by_another_parser_is_skipped_and_listed(factory, stored_with_nuls) -> None:
    forget_counts(factory)
    with factory() as s, s.begin():
        s.execute(text("UPDATE documents SET parser = 'pypdf 0.0.1' WHERE name = 'a'"))
    result = fill(stored_with_nuls.docs, factory)
    ((_, name, why),) = result.skipped
    assert name == "a" and "pypdf 0.0.1" in why and "different parser" in why
    assert count_columns(factory)["a"] == (None, None, None)


def test_a_pdf_that_cannot_be_read_as_text_is_skipped_with_the_reason(tmp_path, factory) -> None:
    blank = make_doc(tmp_path, "blank", [""])  # a page with no text: it reads as a scan
    with factory() as s, s.begin():
        s.add(
            Document(
                workspace_id="ws",
                name="blank",
                file_sha256=file_sha256(blank.path),
                page_count=1,
                parser=PARSER,
            )
        )
    result = fill([blank], factory)
    ((_, name, why),) = result.skipped
    assert name == "blank" and "looks scanned" in why
    assert count_columns(factory)["blank"] == (None, None, None)


def test_a_second_run_changes_nothing(factory, stored_with_nuls) -> None:
    forget_counts(factory)
    first = fill(stored_with_nuls.docs, factory)
    after_first = document_rows(factory)
    second = fill(stored_with_nuls.docs, factory)
    assert len(first.filled) == 2
    assert second.filled == [] and second.skipped == [] and second.already_had == 2
    assert document_rows(factory) == after_first


def test_a_dry_run_writes_nothing_and_reports_what_a_real_run_would_write(
    factory, stored_with_nuls
) -> None:
    forget_counts(factory)
    before = document_rows(factory)
    dry = fill(stored_with_nuls.docs, factory, dry_run=True)
    assert document_rows(factory) == before  # not one value written
    assert dry.dry_run is True and len(dry.filled) == 2
    real = fill(stored_with_nuls.docs, factory)
    assert [(r.document, r.report) for r in dry.filled] == [
        (r.document, r.report) for r in real.filled
    ]


def test_filling_counts_sends_nothing_to_openai_and_touches_no_chunks_or_vectors(
    factory, stored_with_nuls, monkeypatch
) -> None:
    chunks_before, cache_before = stored_vectors(factory), cache_row_count(factory)
    facts_before = chunk_facts(factory)
    forget_counts(factory)

    def refuse(*args, **kwargs):
        raise AssertionError("filling counts must not embed anything")

    monkeypatch.setattr(ingest_module, "OpenAIEmbedder", refuse)
    monkeypatch.setattr(ingest_module, "embed_with_cache", refuse)
    monkeypatch.setattr(ingest_module, "embed_texts", refuse)
    fill(stored_with_nuls.docs, factory)
    assert stored_vectors(factory) == chunks_before and chunk_facts(factory) == facts_before
    assert cache_row_count(factory) == cache_before


def test_a_row_filled_by_someone_else_while_we_read_is_not_overwritten(
    factory, stored_with_nuls, monkeypatch
) -> None:
    forget_counts(factory)
    real_read = ingest_module.read_document

    def read_then_lose_the_race(parser, path):
        report = real_read(parser, path)
        set_counts(factory, "a", SENTINEL)  # another process fills the row first
        return report

    monkeypatch.setattr(ingest_module, "read_document", read_then_lose_the_race)
    result = fill(stored_with_nuls.docs, factory)
    assert count_columns(factory)["a"] == SENTINEL
    assert [(d, why) for _, d, why in result.skipped] == [("a", "filled by someone else meanwhile")]


def test_the_same_name_in_two_workspaces_is_filled_separately(
    tmp_path, factory, monkeypatch
) -> None:
    monkeypatch.setattr(pdf_text, "PdfReader", NulReader)
    one = make_doc(tmp_path, "same", [words(0, 5)], workspace="w1")
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    two = make_doc(other_dir, "same", [words(0, 7)], workspace="w2")
    run([one, two], factory, FakeEmbedder())
    forget_counts(factory)
    result = fill([one, two], factory)
    assert [(r.workspace, r.document) for r in result.filled] == [("w1", "same"), ("w2", "same")]
    with factory() as s:
        rows = s.execute(
            text("SELECT workspace_id, characters_parsed FROM documents ORDER BY workspace_id")
        ).all()
    assert all(parsed is not None for _, parsed in rows)


# --- the command ---------------------------------------------------------------------------------


@pytest.fixture
def stored_by_the_command(command, engine, factory, tmp_path):
    """Three documents stored through main(), then made to look like Phase 1 rows (no counts)."""
    assert main(["--yes", "--workers", "1"]) == 0
    command.built.clear()  # storing the documents needed an embedder; filling counts must not
    forget_counts(factory)
    command.monkeypatch.setattr(
        ingest_module,
        "get_settings",
        lambda: Settings(_env_file=None),  # no OpenAI key at all
    )
    return command


def test_the_command_refuses_to_write_without_yes_and_writes_nothing(
    stored_by_the_command, factory, capsys
) -> None:
    before = document_rows(factory)
    assert main(["--fill-counts", "--workers", "1"]) == 2
    out = capsys.readouterr().out
    assert "--dry-run" in out and "--yes" in out and "no money" in out
    assert document_rows(factory) == before


def test_the_command_dry_run_prints_the_table_and_writes_nothing(
    stored_by_the_command, factory, capsys
) -> None:
    before = document_rows(factory)
    assert main(["--fill-counts", "--dry-run", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "nothing is written" in out
    for name in ("d0", "d1", "d2"):
        assert name in out
    assert "would be filled: 3" in out
    assert document_rows(factory) == before
    assert stored_by_the_command.built == []  # no embedder was ever created


def test_the_command_writes_the_counts_with_yes_and_needs_no_openai_key(
    stored_by_the_command, factory, capsys
) -> None:
    assert main(["--fill-counts", "--yes", "--workers", "1"]) == 0
    assert "filled: 3" in capsys.readouterr().out
    assert all(parsed is not None for parsed, _, _ in count_columns(factory).values())
    assert stored_by_the_command.built == []
    assert main(["--fill-counts", "--yes", "--workers", "1"]) == 0  # and again: nothing to do
    assert "already had counts: 3" in capsys.readouterr().out


def test_the_command_lists_what_it_skipped_and_exits_with_an_error(
    stored_by_the_command, factory, capsys
) -> None:
    docs = ingest_module.load_corpus(None)
    docs[1].path.unlink()
    assert main(["--fill-counts", "--dry-run", "--workers", "1"]) == 1
    out = capsys.readouterr().out
    assert "skipped: 1" in out and "d1" in out and "PDF not found" in out


def test_the_table_puts_the_worst_documents_first_and_flags_those_over_the_limit(
    tmp_path, factory, monkeypatch, capsys
) -> None:
    class TwoKindsOfReader(NulReader):
        def __init__(self, path) -> None:
            super().__init__(path)
            if Path(path).name == "clean.pdf":
                self.pages = [SimpleNamespace(extract_text=lambda: "Plain clean text, no NULs.")]

    monkeypatch.setattr(pdf_text, "PdfReader", TwoKindsOfReader)
    docs = [make_doc(tmp_path, "clean", [words(0, 5)]), make_doc(tmp_path, "dirty", [words(0, 5)])]
    run(docs, factory, FakeEmbedder())
    forget_counts(factory)
    result = fill(docs, factory, dry_run=True)
    print_fill_result(result)
    lines = capsys.readouterr().out.splitlines()
    rows = [line for line in lines if line.startswith("ws ")]
    assert rows[0].split()[1] == "dirty" and rows[1].split()[1] == "clean"  # worst first
    assert "FLAGGED" in rows[0] and "FLAGGED" not in rows[1]
    assert any("flagged: 1" in line for line in lines)


def test_the_report_never_contains_document_text(tmp_path, factory, monkeypatch, capsys) -> None:
    class SecretReader(NulReader):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.pages = [SimpleNamespace(extract_text=lambda: "SECRET-PAGE-TEXT with \x00 a NUL")]

    monkeypatch.setattr(pdf_text, "PdfReader", SecretReader)
    doc = make_doc(tmp_path, "a", [words(0, 5)])
    run([doc], factory, FakeEmbedder())
    forget_counts(factory)
    print_fill_result(fill([doc], factory, dry_run=True))
    assert "SECRET-PAGE-TEXT" not in capsys.readouterr().out


def test_without_a_database_address_the_command_says_so_plainly_and_stops(
    monkeypatch, capsys
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(db_module, "get_settings", lambda: Settings(_env_file=None))
    assert main(["--dry-run"]) == 2
    out = capsys.readouterr().out
    assert "DATABASE_URL is not set" in out and ".env.example" in out
    assert "Traceback" not in out


# --- the large model's rows are invisible to the "already stored" check, the summaries and
# --- --fill-counts: they are other rows of the same documents, under another model name --------

LARGE = LARGE_EMBEDDING_MODEL


def copy_rows_to_large(factory, *names: str) -> None:
    """Give the named documents a second set of rows: the same chunks under the large model."""
    with factory() as s, s.begin():
        s.execute(
            text(
                "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, token_count, "
                "pages, section, embedding, embedding_model) "
                "SELECT c.workspace_id, c.document_id, c.chunk_index, c.text, c.token_count, "
                "c.pages, c.section, c.embedding, :large FROM chunks c "
                "JOIN documents d ON d.id = c.document_id "
                "WHERE c.embedding_model = :small AND d.name = ANY(:names)"
            ),
            {"large": LARGE, "small": EMBEDDING_MODEL, "names": list(names)},
        )


def drop_small_rows(factory, name: str) -> None:
    with factory() as s, s.begin():
        s.execute(
            text(
                "DELETE FROM chunks WHERE embedding_model = :small AND document_id IN "
                "(SELECT id FROM documents WHERE name = :n)"
            ),
            {"small": EMBEDDING_MODEL, "n": name},
        )


def all_chunk_rows(factory) -> list[tuple]:
    """Every column of every chunk row (also where it sits on disk), in a fixed order."""
    with factory() as s:
        return [tuple(r) for r in s.execute(text("SELECT ctid::text, * FROM chunks ORDER BY id"))]


def rows_of(factory, model: str) -> list[tuple]:
    with factory() as s:
        rows = s.execute(
            text("SELECT ctid::text, * FROM chunks WHERE embedding_model = :m ORDER BY id"),
            {"m": model},
        )
        return [tuple(r) for r in rows]


@pytest.fixture
def mixed_corpus(tmp_path, factory):
    """Four documents: the first two with small AND large rows, one with only large rows, one
    with only small rows, and a fourth that is not stored at all."""
    both = make_doc(tmp_path, "both", [words(0, 30)])
    large_only = make_doc(tmp_path, "large_only", [words(0, 30)])
    small_only = make_doc(tmp_path, "small_only", [words(0, 30)])
    fresh = make_doc(tmp_path, "fresh", [words(100, 30)])  # text nobody has embedded yet
    run([both, large_only, small_only], factory, FakeEmbedder())
    copy_rows_to_large(factory, "both", "large_only")
    drop_small_rows(factory, "large_only")
    return SimpleNamespace(docs=[both, large_only, small_only, fresh])


def test_the_already_stored_check_looks_only_at_the_model_it_is_asked_about(
    mixed_corpus, factory
) -> None:
    def states(model: str) -> dict[str, str]:
        planned = plan_documents(mixed_corpus.docs, factory, model)
        return {p.doc.document: p.state for p in planned}

    assert states(EMBEDDING_MODEL) == {
        "both": "stored",
        "large_only": "pending",  # large rows do not make a document stored for the small model
        "small_only": "stored",
        "fresh": "pending",
    }
    assert states(LARGE) == {
        "both": "stored",
        "large_only": "stored",
        "small_only": "pending",
        "fresh": "pending",
    }


def test_the_summary_counts_only_documents_stored_under_the_model_being_ingested(
    mixed_corpus, factory, capsys
) -> None:
    large_before = rows_of(factory, LARGE)
    embedder = FakeEmbedder()
    result = run(mixed_corpus.docs, factory, embedder)

    summary = result.workspaces["ws"]
    assert summary.documents == 4 and summary.already_stored == 2  # both, small_only
    assert summary.to_embed == 2 and summary.stored_now == 2  # large_only, fresh
    # large_only's text was embedded before, so its vector comes from the cache; only fresh is sent.
    assert sum(len(r) for r in embedder.requests) == 1 and summary.reused_chunks == 1

    print_result(result, dry_run=False, max_cost_usd=0.4)
    printed = capsys.readouterr().out
    assert "large" not in printed and "@1536" not in printed and "0.13" not in printed
    assert "price: $0.02 per million tokens" in printed

    assert rows_of(factory, LARGE) == large_before  # the large rows were not touched
    assert len(rows_of(factory, EMBEDDING_MODEL)) == 4  # one small row per document, now
    again = run(mixed_corpus.docs, factory, ForbiddenEmbedder())
    assert again.workspaces["ws"].already_stored == 4 and again.workspaces["ws"].to_embed == 0


def test_a_dry_run_counts_and_lists_only_what_the_small_model_still_needs(
    mixed_corpus, factory, capsys
) -> None:
    before = all_chunk_rows(factory)
    result = run(mixed_corpus.docs, factory, None, dry_run=True)
    summary = result.workspaces["ws"]
    assert (summary.already_stored, summary.to_embed, summary.chunks) == (2, 2, 2)
    print_result(result, dry_run=True, max_cost_usd=0.4)
    assert "large" not in capsys.readouterr().out
    assert all_chunk_rows(factory) == before  # a dry run writes nothing


def test_fill_counts_counts_documents_not_rows_and_leaves_every_chunk_row_alone(
    tmp_path, factory
) -> None:
    docs = [make_doc(tmp_path, "a", [words(0, 30)]), make_doc(tmp_path, "b", [words(0, 30)])]
    run(docs, factory, FakeEmbedder())
    recorded = count_columns(factory)
    forget_counts(factory)
    copy_rows_to_large(factory, "a", "b")
    chunks_before = all_chunk_rows(factory)
    assert len(chunks_before) == 4  # two documents, each with a small row and a large row

    result = fill(docs, factory)
    assert len(result.filled) == 2 and result.already_had == 0 and result.skipped == []
    assert count_columns(factory) == recorded  # filled with what ingestion itself recorded
    assert all_chunk_rows(factory) == chunks_before  # neither model's rows were touched

    again = fill(docs, factory)
    assert again.filled == [] and again.already_had == 2  # documents, not 4 rows
    assert all_chunk_rows(factory) == chunks_before


# --- every query on the three tables runs inside a workspace scope (row-level security) ----------


def _scoped_calls(engine, call) -> list[tuple[str, str | None]]:
    """Run ``call`` and return, in order, what each statement did: ("scope", workspace) for the
    switch to rag_app and the workspace setting, ("table", None) for a statement on a table."""
    from sqlalchemy import event

    seen: list[tuple[str, str | None]] = []
    role_switched = False

    def capture(conn, cursor, statement, parameters, context, executemany) -> None:
        nonlocal role_switched
        if statement.startswith("SET LOCAL ROLE rag_app"):
            role_switched = True
        elif "set_config" in statement and role_switched:
            values = parameters.values() if isinstance(parameters, dict) else parameters
            workspace = next(v for v in values if isinstance(v, str) and v.startswith("w"))
            seen.append(("scope", workspace))
            role_switched = False
        elif any(t in statement for t in ("documents", "chunks", "embedding_cache")):
            seen.append(("table", None))

    event.listen(engine, "before_cursor_execute", capture)
    try:
        call()
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    return seen


def test_every_ingestion_and_retrieval_query_runs_inside_its_workspace_scope(
    tmp_path, factory, engine
) -> None:
    from eval.answer_cache import corpus_fingerprint
    from eval.experiments.hybrid import keyword_search
    from src.retrieval.vector import search

    doc = make_doc(tmp_path, "a", [words(0, 100)], workspace="wscope")
    prepared = ingest_module.prepare_document(doc, WordEncoder())
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = 1.0
    cache = EmbeddingCache(factory)

    def in_session(fn):
        def go():
            with factory() as session:
                fn(session)

        return go

    calls = {
        "store_document": lambda: ingest_module.store_document(
            factory, prepared, [vector] * len(prepared.chunks), EMBEDDING_MODEL
        ),
        "plan_documents": lambda: ingest_module.plan_documents([doc], factory, EMBEDDING_MODEL),
        "cache store": lambda: cache.store("wscope", EMBEDDING_MODEL, [("a" * 64, vector, 3)]),
        "cache lookup": lambda: cache.lookup("wscope", EMBEDDING_MODEL, ["a" * 64]),
        "search": in_session(
            lambda s: search(
                s, workspace_id="wscope", query_embedding=vector, embedding_model=EMBEDDING_MODEL
            )
        ),
        "keyword search": in_session(
            lambda s: keyword_search(
                s,
                workspace_id="wscope",
                question="words",
                query_embedding=vector,
                embedding_model=EMBEDDING_MODEL,
            )
        ),
        "corpus fingerprint": lambda: corpus_fingerprint(factory, "wscope", EMBEDDING_MODEL),
    }
    for name, call in calls.items():
        seen = _scoped_calls(engine, call)
        assert seen, name
        # The first thing done is the scope, for this workspace; every table statement follows.
        assert seen[0] == ("scope", "wscope"), (name, seen[:3])
        assert {kind for kind, _ in seen[1:]} <= {"table", "scope"}, name
    assert counts(factory) == (1, len(prepared.chunks))  # stored under the policy
