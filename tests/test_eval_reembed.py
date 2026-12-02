"""The re-embedding tool: copy the stored chunks of the two evaluation workspaces under the large
model's name, insert only, resumable, with caps. Only fakes: nothing here reaches OpenAI, and no
test can reach the real database (the guard below makes any attempt fail loudly)."""

import json
import math
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

import eval.reembed as reembed
from eval.datasets import EvalQuestion
from eval.labels import embedded_text, label_for
from eval.reembed import (
    CHUNKS_CAP_USD,
    PILOT_CAP_USD,
    QUESTIONS_CAP_USD,
    TARGET_MODEL,
    WORKSPACES,
    CheckedEmbedder,
    main,
    plan_all,
    reembed_workspace,
)
from src.common.config import Settings
from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document
from src.ingestion.cache import EmbeddingCache, text_sha256
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import (
    LARGE_EMBEDDING_MODEL,
    META_EMBEDDING_MODEL,
    EmbeddingError,
    EmbeddingResult,
    cost_usd,
)
from tests.test_ingestion_chunking import WordEncoder
from tests.test_retrieval_vector import unit

pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch: pytest.MonkeyPatch, engine) -> None:
    """No test may reach the real database, the real key or the real OpenAI client."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test must not reach the real database, key or OpenAI")

    monkeypatch.setattr(reembed, "make_engine", refuse)
    monkeypatch.setattr(reembed, "get_settings", refuse)
    monkeypatch.setattr(reembed, "OpenAIEmbedder", refuse)
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE embedding_cache"))


# --- the corpus and the fakes ------------------------------------------------------------------

WORDS = 10  # words (fake tokens) per chunk


def add_corpus(session, workspace: str, docs: dict[str, int]) -> None:
    """Documents with that many chunks each, stored under the small model, like the real ones."""
    for name, chunks in docs.items():
        document = Document(
            workspace_id=workspace, name=name, file_sha256="x", page_count=chunks, parser="test"
        )
        session.add(document)
        session.flush()
        for i in range(chunks):
            session.add(
                Chunk(
                    workspace_id=workspace,
                    document_id=document.id,
                    chunk_index=i,
                    text=" ".join(f"{name}-{i}-w{j}" for j in range(WORDS)),
                    token_count=WORDS,
                    pages=[i + 1],
                    section=["Item 7", f"Part {i}"] if i % 2 else None,
                    embedding=unit(i % 50),
                    embedding_model=EMBEDDING_MODEL,
                )
            )
    session.commit()


class FakeLarge:
    """Stands in for the large model: unit-length vectors, one fake token per word, and it
    remembers every request. ``scale`` makes vectors the wrong length; ``bill`` bills too much."""

    model = TARGET_MODEL

    def __init__(
        self,
        *,
        scale: float = 1.0,
        bill: float = 1.0,
        fail_on_request=None,
        model: str | None = None,
    ) -> None:
        if model is not None:
            self.model = model
        self.scale, self.bill, self.fail_on_request = scale, bill, fail_on_request
        self.requests: list[list[str]] = []
        self.reported_models: list[str] = []

    def embed_batch(self, texts) -> EmbeddingResult:
        self.requests.append(list(texts))
        if self.fail_on_request == len(self.requests):
            raise EmbeddingError("embedding request failed: FakeError")
        vectors = []
        for t in texts:
            v = [0.0] * EMBEDDING_DIMENSIONS
            v[int(text_sha256(t)[:6], 16) % EMBEDDING_DIMENSIONS] = self.scale
            vectors.append(v)
        if not self.reported_models:
            self.reported_models.append("text-embedding-3-large")
        billed = int(sum(len(t.split()) for t in texts) * self.bill)
        return EmbeddingResult(vectors=vectors, billed_tokens=billed)

    @property
    def sent_texts(self) -> list[str]:
        return [t for request in self.requests for t in request]


@pytest.fixture
def tool(monkeypatch, engine, session, tmp_path):
    """The command wired to the throwaway database and a fake large model."""
    add_corpus(session, "eval-golden", {"g1": 3, "g2": 2})  # 5 chunks
    add_corpus(session, "eval-financebench", {"f1": 4, "f2": 5})  # 9 chunks
    add_corpus(session, "bakeoff-x", {"b1": 2})  # not an evaluation workspace
    fake = FakeLarge()
    built: list[str] = []

    def make_embedder(key, model):
        built.append(model)
        return fake

    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(reembed, "make_engine", lambda: engine)
    monkeypatch.setattr(reembed, "get_settings", lambda: settings)
    monkeypatch.setattr(reembed, "OpenAIEmbedder", make_embedder)
    monkeypatch.setattr(reembed, "TiktokenEncoder", WordEncoder)
    return SimpleNamespace(
        fake=fake,
        built=built,
        out=tmp_path,
        engine=engine,
        monkeypatch=monkeypatch,
        sessions=sessionmaker(engine, expire_on_commit=False),
    )


def args(tool, *extra: str) -> list[str]:
    return [*extra, "--out-dir", str(tool.out)]


def rows(engine, model: str, workspace: str | None = None) -> list[tuple]:
    sql = "SELECT ctid::text, * FROM chunks WHERE embedding_model = :m"
    params = {"m": model}
    if workspace:
        sql += " AND workspace_id = :w"
        params["w"] = workspace
    with engine.connect() as connection:
        return [tuple(r) for r in connection.execute(text(sql + " ORDER BY id"), params)]


def count(engine, sql: str, **params) -> int:
    with engine.connect() as connection:
        return connection.scalar(text(sql), params)


def log_entries(tool) -> list[dict]:
    path = tool.out / "reembed_log.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- the settings fixed before any run ---------------------------------------------------------


def test_the_settings_are_the_ones_fixed_before_any_run() -> None:
    assert TARGET_MODEL == "text-embedding-3-large@1536" == LARGE_EMBEDDING_MODEL
    assert WORKSPACES == ("eval-golden", "eval-financebench")  # the golden pilot first
    assert (PILOT_CAP_USD, CHUNKS_CAP_USD, QUESTIONS_CAP_USD) == (0.02, 1.60, 0.005)
    assert (reembed.NORM_TOLERANCE, reembed.BILLED_TOLERANCE) == (0.01, 0.01)


# --- the free dry run --------------------------------------------------------------------------


def test_a_dry_run_sends_nothing_writes_nothing_and_needs_no_key(tool, capsys) -> None:
    def forbidden():
        raise AssertionError("a dry run needs no key")

    tool.monkeypatch.setattr(reembed, "get_settings", forbidden)
    before = (rows(tool.engine, EMBEDDING_MODEL), count(tool.engine, "SELECT count(*) FROM chunks"))
    assert main(args(tool)) == 0
    out = capsys.readouterr().out
    assert tool.built == [] and tool.fake.requests == []  # no embedder was even built
    assert (
        rows(tool.engine, EMBEDDING_MODEL),
        count(tool.engine, "SELECT count(*) FROM chunks"),
    ) == before
    assert count(tool.engine, "SELECT count(*) FROM embedding_cache") == 0
    assert "DRY RUN" in out and "nothing is sent" in out
    assert "text-embedding-3-large@1536" in out and "$0.13 per million" in out
    assert "pilot $0.02" in out and "chunks $1.60" in out and "questions $0.005" in out
    assert "--pilot --yes" in out  # what to run next


def test_the_dry_run_plans_exactly_the_missing_chunks_of_the_two_workspaces(tool) -> None:
    plans = {p.workspace: p for p in plan_all(tool.sessions, EmbeddingCache(tool.sessions))}
    assert set(plans) == {"eval-golden", "eval-financebench"}  # not bakeoff-x
    golden, finance = plans["eval-golden"], plans["eval-financebench"]
    assert (golden.small_rows, golden.large_rows, golden.missing) == (5, 0, 5)
    assert (finance.small_rows, finance.large_rows, finance.missing) == (9, 0, 9)
    assert (golden.tokens_to_send, finance.tokens_to_send) == (50, 90)
    assert golden.cost_usd == pytest.approx(50 * 0.13 / 1e6)
    assert finance.cost_usd == pytest.approx(90 * 0.13 / 1e6)


def test_the_plan_leaves_out_what_is_already_embedded_or_already_paid_for(tool) -> None:
    sessions = tool.sessions
    cache = EmbeddingCache(sessions)
    # One chunk already has its large row; two texts of the other workspace are in the cache.
    reembed_workspace(
        "eval-golden",
        sessions=sessions,
        embedder=FakeLarge(),
        cache=cache,
        cap_usd=1.0,
        max_texts=2,
    )
    with sessions() as s:
        texts = [
            r[0]
            for r in s.execute(
                text(
                    "SELECT text FROM chunks WHERE workspace_id = 'eval-financebench' "
                    "ORDER BY id LIMIT 2"
                )
            )
        ]
    cache.store(
        "eval-financebench", TARGET_MODEL, [(text_sha256(t), unit(1), WORDS) for t in texts]
    )
    plans = {p.workspace: p for p in plan_all(sessions, cache)}
    assert (plans["eval-golden"].large_rows, plans["eval-golden"].missing) == (5, 0)
    finance = plans["eval-financebench"]
    assert finance.missing == 9 and finance.reused == 2  # no request needed for those two
    assert finance.tokens_to_send == 70 and finance.cost_usd == pytest.approx(70 * 0.13 / 1e6)


def test_the_dry_run_also_reports_the_questions_and_the_cost_of_re_embedding_everything(
    tool, capsys
) -> None:
    questions = [
        EvalQuestion(
            id=f"q{i}",
            dataset=ds,
            document="d",
            question=f"secret question {i} here",
            expected_answer="a",
            pages=[1],
            type="single_fact",
        )
        for i, ds in enumerate(["golden", "golden", "financebench"])
    ]
    tool.monkeypatch.setattr(reembed, "load_datasets", lambda names: questions)
    assert main(args(tool)) == 0
    out = capsys.readouterr().out
    assert "questions: 3 of 3 vectors are not stored" in out
    assert "every stored document" in out and "16 chunks" in out  # 5 + 9 + 2, all workspaces
    assert "secret question" not in out


def test_the_dry_run_prints_no_chunk_text(tool, capsys) -> None:
    main(args(tool))
    out = capsys.readouterr().out
    assert "-w0" not in out and "Item 7" not in out and "g1-" not in out


# --- paid steps need --yes ---------------------------------------------------------------------


@pytest.mark.parametrize("step", ["--pilot", "--chunks", "--questions"])
def test_a_paid_step_without_yes_shows_the_plan_and_does_nothing(tool, step, capsys) -> None:
    assert main(args(tool, step)) == 2
    out = capsys.readouterr().out
    assert "--yes" in out and "nothing was sent" in out
    assert tool.built == [] and count(tool.engine, "SELECT count(*) FROM embedding_cache") == 0
    assert rows(tool.engine, TARGET_MODEL) == []


def test_only_one_step_can_be_asked_for_at_a_time(tool) -> None:
    with pytest.raises(SystemExit):
        main(args(tool, "--pilot", "--chunks", "--yes"))


# --- the pilot ---------------------------------------------------------------------------------


def test_the_pilot_copies_the_golden_chunks_under_the_large_name_and_stops(tool, capsys) -> None:
    small_before = rows(tool.engine, EMBEDDING_MODEL)
    assert main(args(tool, "--pilot", "--yes")) == 0
    out = capsys.readouterr().out
    assert tool.built == [TARGET_MODEL]  # the embedder is for the large model, by its stored name

    golden_small = rows(tool.engine, EMBEDDING_MODEL, "eval-golden")
    golden_large = rows(tool.engine, TARGET_MODEL, "eval-golden")
    assert len(golden_large) == len(golden_small) == 5
    assert rows(tool.engine, TARGET_MODEL, "eval-financebench") == []  # the pilot is golden only
    assert rows(tool.engine, TARGET_MODEL, "bakeoff-x") == []
    assert rows(tool.engine, EMBEDDING_MODEL) == small_before  # every small row untouched

    with tool.sessions() as s:
        small = {
            (c.document_id, c.chunk_index): c
            for c in s.query(Chunk).filter_by(
                workspace_id="eval-golden", embedding_model=EMBEDDING_MODEL
            )
        }
        large = {
            (c.document_id, c.chunk_index): c
            for c in s.query(Chunk).filter_by(
                workspace_id="eval-golden", embedding_model=TARGET_MODEL
            )
        }
    assert small.keys() == large.keys()
    for key, row in large.items():
        twin = small[key]
        assert (row.text, row.token_count, row.pages, row.section, row.workspace_id) == (
            twin.text,
            twin.token_count,
            twin.pages,
            twin.section,
            twin.workspace_id,
        )
        assert row.embedding_model == "text-embedding-3-large@1536" and len(row.embedding) == 1536
    assert sorted(tool.fake.sent_texts) == sorted(c.text for c in small.values())  # sent as stored
    assert (
        count(
            tool.engine,
            "SELECT count(*) FROM embedding_cache WHERE embedding_model = :m",
            m=TARGET_MODEL,
        )
        == 5
    )
    assert "PILOT DONE" in out and "stop" in out.lower() and "--chunks" in out
    assert out.count("PASS") >= 4 and "FAIL" not in out


def test_the_pilot_records_what_it_did_and_the_model_name_the_api_reported(tool) -> None:
    assert main(args(tool, "--pilot", "--yes")) == 0
    (entry,) = log_entries(tool)
    assert entry["step"] == "pilot" and entry["workspaces"] == ["eval-golden"]
    assert entry["chunks_stored"] == 5 and entry["billed_tokens"] == 50
    assert entry["cost_usd"] == pytest.approx(50 * 0.13 / 1e6)
    assert entry["reported_models"] == ["text-embedding-3-large"]
    assert entry["embedding_model"] == "text-embedding-3-large@1536"
    assert all(c["ok"] for c in entry["checks"]) and {c["name"] for c in entry["checks"]} >= {
        "every chunk has a large row",
        "vectors",
        "billed tokens",
        "cache",
    }
    assert "date" in entry and entry["stopped_because"] is None


def test_the_log_and_the_console_never_hold_chunk_text(tool, capsys) -> None:
    main(args(tool, "--pilot", "--yes"))
    saved = (tool.out / "reembed_log.jsonl").read_text(encoding="utf-8")
    shown = capsys.readouterr().out
    assert "g1-0-w0" not in saved and "g1-0-w0" not in shown and "Item 7" not in saved


def test_a_pilot_that_bills_more_than_the_stored_counts_says_so_and_fails(tool, capsys) -> None:
    tool.fake.bill = 1.5
    assert main(args(tool, "--pilot", "--yes")) == 2
    out = capsys.readouterr().out
    assert "FAIL" in out and "billed tokens" in out and "PILOT DONE" in out
    (entry,) = log_entries(tool)
    assert [c["ok"] for c in entry["checks"] if c["name"] == "billed tokens"] == [False]


def test_a_billing_within_one_percent_passes(tool) -> None:
    tool.fake.bill = 1.005
    assert main(args(tool, "--pilot", "--yes")) == 0


def test_a_pilot_cap_stops_it_before_the_request_that_would_pass_the_cap(tool, capsys) -> None:
    tool.monkeypatch.setattr(reembed, "PILOT_CAP_USD", 20 * 0.13 / 1e6)  # room for 20 tokens
    assert main(args(tool, "--pilot", "--yes")) == 2
    out = capsys.readouterr().out
    assert "cost cap" in out and "PILOT DONE" not in out
    # g1 (3 chunks, 30 tokens) is one request of 30 tokens: over 20, so nothing at all was sent.
    assert tool.fake.requests == [] and rows(tool.engine, TARGET_MODEL) == []


# --- the chunks, resumable, insert only --------------------------------------------------------


def test_the_chunks_step_is_refused_until_the_golden_pilot_is_done(tool, capsys) -> None:
    assert main(args(tool, "--chunks", "--yes")) == 2
    out = capsys.readouterr().out
    assert "pilot" in out and "eval-golden" in out
    assert tool.built == [] and rows(tool.engine, TARGET_MODEL) == []


def test_the_chunks_step_finishes_the_job_without_paying_for_the_pilot_again(tool, capsys) -> None:
    main(args(tool, "--pilot", "--yes"))
    pilot_texts = len(tool.fake.sent_texts)
    small_before = rows(tool.engine, EMBEDDING_MODEL)
    assert main(args(tool, "--chunks", "--yes")) == 0
    out = capsys.readouterr().out
    assert len(tool.fake.sent_texts) - pilot_texts == 9  # only the FinanceBench chunks
    assert len(rows(tool.engine, TARGET_MODEL, "eval-financebench")) == 9
    assert len(rows(tool.engine, TARGET_MODEL, "eval-golden")) == 5
    assert rows(tool.engine, TARGET_MODEL, "bakeoff-x") == []  # not an evaluation workspace
    assert rows(tool.engine, EMBEDDING_MODEL) == small_before  # the small rows: identical
    assert "small-model rows unchanged" in out and "14 of 14" in out
    pilot, chunks = log_entries(tool)
    assert (
        chunks["step"] == "chunks"
        and chunks["chunks_stored"] == 9
        and chunks["billed_tokens"] == 90
    )


def test_running_it_again_sends_nothing_and_stores_nothing(tool) -> None:
    main(args(tool, "--pilot", "--yes"))
    main(args(tool, "--chunks", "--yes"))
    sent, stored = len(tool.fake.requests), rows(tool.engine, TARGET_MODEL)
    assert main(args(tool, "--chunks", "--yes")) == 0
    assert len(tool.fake.requests) == sent and rows(tool.engine, TARGET_MODEL) == stored


def test_existing_rows_are_never_updated_or_deleted(tool) -> None:
    # A large row that already exists keeps its exact vector; its chunk is not sent again.
    with tool.sessions() as s, s.begin():
        twin = (
            s.query(Chunk)
            .filter_by(workspace_id="eval-golden", embedding_model=EMBEDDING_MODEL, chunk_index=0)
            .first()
        )
        s.add(
            Chunk(
                workspace_id=twin.workspace_id,
                document_id=twin.document_id,
                chunk_index=0,
                text="a different text in the existing row",
                token_count=3,
                pages=[9],
                section=None,
                embedding=unit(7),
                embedding_model=TARGET_MODEL,
            )
        )
    existing = rows(tool.engine, TARGET_MODEL)
    assert main(args(tool, "--pilot", "--yes")) == 0
    after = rows(tool.engine, TARGET_MODEL, "eval-golden")
    assert existing[0] in after  # byte for byte, also where it sits on disk
    assert len(after) == 5 and len(tool.fake.sent_texts) == 4  # 4 missing chunks were sent
    assert "a different text in the existing row" not in tool.fake.sent_texts


def test_a_cap_stops_before_the_request_that_would_pass_it_and_a_rerun_pays_only_the_rest(
    tool,
) -> None:
    sessions, cache = tool.sessions, EmbeddingCache(tool.sessions)
    fake = FakeLarge()
    first = reembed_workspace(
        "eval-financebench",
        sessions=sessions,
        embedder=fake,
        cache=cache,
        cap_usd=50 * 0.13 / 1e6,
        max_texts=2,
    )  # 9 chunks, 2 per request
    assert first.chunks_stored == 4 and first.billed_tokens == 40  # two requests of 20 tokens
    assert first.stopped_because and "cost cap" in first.stopped_because
    assert len(fake.requests) == 2  # the third request was never sent

    second = reembed_workspace(
        "eval-financebench", sessions=sessions, embedder=fake, cache=cache, cap_usd=1.0, max_texts=2
    )
    assert second.stopped_because is None and second.chunks_stored == 5
    assert first.billed_tokens + second.billed_tokens == 90  # every token paid for once
    assert len(rows(tool.engine, TARGET_MODEL, "eval-financebench")) == 9


def test_the_chunk_cap_counts_what_the_earlier_steps_already_spent(tool) -> None:
    sessions, cache = tool.sessions, EmbeddingCache(tool.sessions)
    result = reembed_workspace(
        "eval-financebench",
        sessions=sessions,
        embedder=FakeLarge(),
        cache=cache,
        cap_usd=60 * 0.13 / 1e6,
        base_tokens=40,
        max_texts=2,
    )
    assert result.billed_tokens == 20 and result.stopped_because  # 40 + 20 = 60 fits, 80 does not


def test_a_failed_request_keeps_what_was_stored_and_a_rerun_sends_only_the_rest(tool) -> None:
    sessions, cache = tool.sessions, EmbeddingCache(tool.sessions)
    fake = FakeLarge(fail_on_request=2)
    failed = reembed_workspace(
        "eval-financebench", sessions=sessions, embedder=fake, cache=cache, cap_usd=1.0, max_texts=2
    )
    assert failed.chunks_stored == 2 and "request failed" in failed.stopped_because
    assert len(rows(tool.engine, TARGET_MODEL, "eval-financebench")) == 2  # the first request's
    assert (
        count(
            tool.engine,
            "SELECT count(*) FROM embedding_cache WHERE embedding_model = :m",
            m=TARGET_MODEL,
        )
        == 2
    )
    fake.fail_on_request = None
    again = reembed_workspace(
        "eval-financebench", sessions=sessions, embedder=fake, cache=cache, cap_usd=1.0, max_texts=2
    )
    assert again.stopped_because is None and again.chunks_stored == 7
    assert sum(len(r) for r in fake.requests) == 2 + 2 + 7  # the failed request was sent twice


def test_a_vector_of_the_wrong_length_is_neither_stored_nor_cached(tool) -> None:
    sessions, cache = tool.sessions, EmbeddingCache(tool.sessions)
    bad = FakeLarge(scale=2.0)  # unit vectors scaled to a norm of 2
    result = reembed_workspace(
        "eval-golden",
        sessions=sessions,
        embedder=CheckedEmbedder(bad),
        cache=cache,
        cap_usd=1.0,
        max_texts=2,
    )
    assert result.chunks_stored == 0 and "length" in result.stopped_because
    assert rows(tool.engine, TARGET_MODEL) == []
    assert (
        count(tool.engine, "SELECT count(*) FROM embedding_cache") == 0
    )  # a bad vector is not kept


@pytest.mark.parametrize(
    ("scale", "accepted"), [(1.0, True), (1.005, True), (0.995, True), (1.02, False), (0.97, False)]
)
def test_a_vector_must_have_a_length_within_one_percent_of_one(scale, accepted) -> None:
    checked = CheckedEmbedder(FakeLarge(scale=scale))
    if accepted:
        assert len(checked.embed_batch(["one two"]).vectors) == 1
    else:
        with pytest.raises(EmbeddingError):
            checked.embed_batch(["one two"])


def test_a_vector_with_a_value_that_is_not_a_number_is_refused() -> None:
    class Nan(FakeLarge):
        def embed_batch(self, texts):
            result = super().embed_batch(texts)
            result.vectors[0][0] = math.nan
            return result

    with pytest.raises(EmbeddingError):
        CheckedEmbedder(Nan()).embed_batch(["one"])


def test_the_checked_embedder_passes_the_model_name_and_the_reported_names_through() -> None:
    inner = FakeLarge()
    checked = CheckedEmbedder(inner)
    assert checked.model == TARGET_MODEL and checked.reported_models == []
    checked.embed_batch(["one"])
    assert checked.reported_models == ["text-embedding-3-large"]


# --- the questions -----------------------------------------------------------------------------


@pytest.fixture
def questions(tool):
    items = [
        EvalQuestion(
            id=f"q{i}",
            dataset=ds,
            document="d",
            question=f"secret question {i} here",
            expected_answer="a",
            pages=[1],
            type="single_fact",
        )
        for i, ds in enumerate(["golden", "golden", "financebench"])
    ]
    tool.monkeypatch.setattr(reembed, "load_datasets", lambda names: items)
    return items


def test_the_questions_are_embedded_once_under_the_large_name_in_their_own_workspace(
    tool, questions, capsys
) -> None:
    assert main(args(tool, "--questions", "--yes")) == 0
    out = capsys.readouterr().out
    assert tool.built == [TARGET_MODEL] and len(tool.fake.sent_texts) == 3
    with tool.engine.connect() as connection:
        stored = sorted(
            tuple(r)
            for r in connection.execute(
                text("SELECT workspace_id, embedding_model, text_sha256 FROM embedding_cache")
            )
        )
    expected = sorted(
        (ws, TARGET_MODEL, text_sha256(q.question))
        for q, ws in zip(
            questions, ["eval-golden", "eval-golden", "eval-financebench"], strict=True
        )
    )
    assert stored == expected
    assert "secret question" not in out
    (entry,) = log_entries(tool)
    assert entry["step"] == "questions" and entry["billed_tokens"] == 12  # 4 words each
    assert entry["reported_models"] == ["text-embedding-3-large"]

    assert main(args(tool, "--questions", "--yes")) == 0  # a second time: nothing to send
    assert len(tool.fake.sent_texts) == 3


def test_the_question_cap_stops_before_anything_is_sent(tool, questions, capsys) -> None:
    tool.monkeypatch.setattr(reembed, "QUESTIONS_CAP_USD", 5 * 0.13 / 1e6)  # room for 5 tokens
    assert main(args(tool, "--questions", "--yes")) == 2
    assert "cost cap" in capsys.readouterr().out
    assert tool.fake.requests == [] and tool.built == []
    assert count(tool.engine, "SELECT count(*) FROM embedding_cache") == 0


def test_inserting_a_twin_that_already_exists_leaves_the_existing_row_exactly_as_it_is(
    tool,
) -> None:
    # As if two runs raced: the same chunk is offered again with a different vector and text.
    main(args(tool, "--pilot", "--yes"))
    before = rows(tool.engine, TARGET_MODEL, "eval-golden")
    with tool.sessions() as s:
        row = (
            s.query(Chunk)
            .filter_by(workspace_id="eval-golden", embedding_model=TARGET_MODEL)
            .first()
        )
        offered = reembed.MissingChunk(
            row.document_id, row.chunk_index, "other text", 2, (9,), None
        )
    stored = reembed.store_rows(tool.sessions, "eval-golden", [offered], [unit(3)])
    assert stored == 0  # nothing was inserted
    assert rows(tool.engine, TARGET_MODEL, "eval-golden") == before  # and nothing was changed


# --- row 8: the labelled variant (`--variant meta`) --------------------------------------------
#
# The same machinery, but what is embedded is the document's label, a blank line and the chunk, and
# what is stored is the chunk alone, under the name text-embedding-3-small+meta-v1.

META_NAME = META_EMBEDDING_MODEL
GOLDEN_DOCS = {"nist-ai-rmf-1-0": 3, "lost-in-the-middle": 2}  # 5 chunks
FINANCE_DOCS = {"3M_2018_10K": 4, "AMCOR_2023Q2_10Q": 5}  # 9 chunks


@pytest.fixture
def meta(monkeypatch, engine, session, tmp_path):
    """The command wired to the throwaway database, with documents that have real names."""
    add_corpus(session, "eval-golden", GOLDEN_DOCS)
    add_corpus(session, "eval-financebench", FINANCE_DOCS)
    add_corpus(session, "bakeoff-x", {"b1": 2})  # not an evaluation workspace
    fake = FakeLarge(model=META_NAME)
    built: list[str] = []

    def make_embedder(key, model):
        built.append(model)
        return fake

    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(reembed, "make_engine", lambda: engine)
    monkeypatch.setattr(reembed, "get_settings", lambda: settings)
    monkeypatch.setattr(reembed, "OpenAIEmbedder", make_embedder)
    monkeypatch.setattr(reembed, "TiktokenEncoder", WordEncoder)
    return SimpleNamespace(
        fake=fake,
        built=built,
        out=tmp_path,
        engine=engine,
        monkeypatch=monkeypatch,
        sessions=sessionmaker(engine, expire_on_commit=False),
    )


def meta_args(meta, *extra: str) -> list[str]:
    return args(meta, "--variant", "meta", *extra)


def label_words(document: str) -> int:
    return len(label_for(document).split())


def chunks_of(engine, workspace: str, model: str = EMBEDDING_MODEL) -> list[tuple]:
    """(document name, chunk index, text, token count, pages, section) of a workspace's rows."""
    with engine.connect() as connection:
        return [
            tuple(r)
            for r in connection.execute(
                text(
                    "SELECT d.name, c.chunk_index, c.text, c.token_count, c.pages, c.section "
                    "FROM chunks c JOIN documents d ON d.id = c.document_id "
                    "WHERE c.workspace_id = :w AND c.embedding_model = :m "
                    "ORDER BY d.name, c.chunk_index"
                ),
                {"w": workspace, "m": model},
            )
        ]


def expected_texts(engine, workspace: str) -> list[str]:
    return sorted(
        embedded_text(label_for(doc), body) for doc, _, body, *_ in chunks_of(engine, workspace)
    )


def test_the_labelled_variants_settings_are_the_ones_fixed_before_any_run() -> None:
    assert META_NAME == "text-embedding-3-small+meta-v1"
    assert (reembed.META_PILOT_CAP_USD, reembed.META_CHUNKS_CAP_USD) == (0.01, 0.26)
    assert reembed.META_VARIANT.name == META_NAME and reembed.META_VARIANT.sends_label
    assert reembed.LARGE_VARIANT.name == TARGET_MODEL and not reembed.LARGE_VARIANT.sends_label
    assert set(reembed.VARIANTS) == {"large", "meta"}
    assert reembed.build_parser().parse_args([]).variant == "large"  # row 7's behaviour is default
    with pytest.raises(SystemExit):
        reembed.build_parser().parse_args(["--variant", "other"])


def test_meta_the_dry_run_shows_every_label_and_sends_nothing(meta, capsys) -> None:
    before = (rows(meta.engine, EMBEDDING_MODEL), count(meta.engine, "SELECT count(*) FROM chunks"))
    assert main(meta_args(meta)) == 0
    out = capsys.readouterr().out
    assert meta.built == [] and meta.fake.requests == []
    assert (
        rows(meta.engine, EMBEDDING_MODEL),
        count(meta.engine, "SELECT count(*) FROM chunks"),
    ) == before
    assert count(meta.engine, "SELECT count(*) FROM embedding_cache") == 0
    for document in [*GOLDEN_DOCS, *FINANCE_DOCS]:
        assert f"{document}  {label_for(document)}" in out  # every document and its label
    assert out.count("Document: ") == 4  # and no label for the workspace that is not evaluated
    assert "text-embedding-3-small+meta-v1" in out and "$0.02 per million" in out
    assert "pilot $0.01" in out and "chunks $0.26" in out and "questions" in out
    assert "-w0" not in out and "Item 7" not in out  # no chunk text


def test_meta_the_plan_counts_the_label_in_the_tokens_to_send(meta) -> None:
    plans = {
        p.workspace: p
        for p in plan_all(meta.sessions, EmbeddingCache(meta.sessions), reembed.META_VARIANT)
    }
    golden = 3 * (WORDS + label_words("nist-ai-rmf-1-0")) + 2 * (
        WORDS + label_words("lost-in-the-middle")
    )
    finance = 4 * (WORDS + label_words("3M_2018_10K")) + 5 * (
        WORDS + label_words("AMCOR_2023Q2_10Q")
    )
    assert plans["eval-golden"].tokens_to_send == golden
    assert plans["eval-financebench"].tokens_to_send == finance
    assert plans["eval-golden"].cost_usd == pytest.approx(golden * 0.02 / 1e6)
    assert (plans["eval-golden"].missing, plans["eval-financebench"].missing) == (5, 9)


def test_meta_the_pilot_sends_label_blank_line_chunk_and_stores_the_chunk_alone(
    meta, capsys
) -> None:
    small_before = rows(meta.engine, EMBEDDING_MODEL)
    assert main(meta_args(meta, "--pilot", "--yes")) == 0
    out = capsys.readouterr().out
    assert meta.built == [META_NAME]  # the embedder is for the labelled name

    sent = sorted(meta.fake.sent_texts)
    assert sent == expected_texts(meta.engine, "eval-golden")  # label, a blank line, the chunk
    assert all("\n\n" in t and t.startswith("Document: ") for t in sent)

    small = chunks_of(meta.engine, "eval-golden", EMBEDDING_MODEL)
    stored = chunks_of(meta.engine, "eval-golden", META_NAME)
    assert len(stored) == len(small) == 5
    assert stored == small  # the stored text, token count, pages and section are the original's
    assert not any(t.startswith("Document: ") for _, _, t, *_ in stored)  # no label stored
    assert chunks_of(meta.engine, "eval-financebench", META_NAME) == []  # the pilot is golden only
    assert rows(meta.engine, META_NAME, "bakeoff-x") == []
    assert rows(meta.engine, EMBEDDING_MODEL) == small_before  # the small rows are untouched

    cache = EmbeddingCache(meta.sessions)
    found = cache.lookup("eval-golden", META_NAME, [text_sha256(t) for t in sent])
    assert len(found) == 5  # the vectors are cached under the hash of the text that was sent
    plain = [text_sha256(body) for _, _, body, *_ in small]
    assert cache.lookup("eval-golden", META_NAME, plain) == {}
    assert "PILOT DONE" in out and "--variant meta --chunks --yes" in out
    assert out.count("PASS") >= 4 and "FAIL" not in out


def test_meta_the_stored_token_count_is_the_chunks_and_the_label_is_billed_on_top(meta) -> None:
    assert main(meta_args(meta, "--pilot", "--yes")) == 0
    (entry,) = log_entries(meta)
    golden_label_tokens = 3 * label_words("nist-ai-rmf-1-0") + 2 * label_words("lost-in-the-middle")
    assert entry["billed_tokens"] == 5 * WORDS + golden_label_tokens
    assert entry["variant"] == "meta" and entry["embedding_model"] == META_NAME
    assert entry["workspaces"] == ["eval-golden"] and entry["cap_usd"] == 0.01
    assert all(c["ok"] for c in entry["checks"])


def test_meta_a_pilot_that_bills_only_the_chunk_and_not_the_label_fails_its_check(
    meta, capsys
) -> None:
    meta.fake.bill = 0.5  # about the share of the text that is not label
    assert main(meta_args(meta, "--pilot", "--yes")) == 2
    out = capsys.readouterr().out
    assert "FAIL" in out and "billed tokens" in out and "PILOT DONE" in out


def test_meta_a_pilot_cap_stops_it_before_a_request_that_would_pass_it(meta, capsys) -> None:
    meta.monkeypatch.setattr(reembed, "META_PILOT_CAP_USD", 20 * 0.02 / 1e6)  # room for 20 tokens
    assert main(meta_args(meta, "--pilot", "--yes")) == 2
    assert "cost cap" in capsys.readouterr().out
    assert meta.fake.requests == [] and rows(meta.engine, META_NAME) == []


def test_meta_the_chunk_cap_counts_what_earlier_steps_already_spent(meta) -> None:
    per_chunk = WORDS + label_words("3M_2018_10K")
    cap = cost_usd(40 + 2 * per_chunk, META_NAME)  # earlier spend 40 tokens, room for one request
    result = reembed_workspace(
        "eval-financebench",
        sessions=meta.sessions,
        embedder=meta.fake,
        cache=EmbeddingCache(meta.sessions),
        cap_usd=cap,
        base_tokens=40,
        max_texts=2,
        variant=reembed.META_VARIANT,
    )
    assert result.chunks_stored == 2 and result.billed_tokens == 2 * per_chunk
    assert result.stopped_because and "cost cap" in result.stopped_because


def test_meta_earlier_spend_is_the_stored_chunks_plus_their_labels(meta) -> None:
    assert reembed.large_tokens(meta.sessions, reembed.META_VARIANT) == 0
    assert main(meta_args(meta, "--pilot", "--yes")) == 0
    expected = (
        5 * WORDS + 3 * label_words("nist-ai-rmf-1-0") + 2 * label_words("lost-in-the-middle")
    )
    assert reembed.large_tokens(meta.sessions, reembed.META_VARIANT) == expected
    assert reembed.large_tokens(meta.sessions) == 0  # the large model has no rows here


def test_meta_the_chunks_step_is_refused_until_the_golden_pilot_is_done(meta, capsys) -> None:
    assert main(meta_args(meta, "--chunks", "--yes")) == 2
    out = capsys.readouterr().out
    assert "the pilot is not finished" in out and "eval-golden" in out
    assert "--variant meta --pilot --yes" in out
    assert meta.built == [] and rows(meta.engine, META_NAME) == []


def test_meta_the_chunks_step_finishes_the_job_with_each_documents_own_label(meta, capsys) -> None:
    main(meta_args(meta, "--pilot", "--yes"))
    pilot_sent = len(meta.fake.sent_texts)
    small_before = rows(meta.engine, EMBEDDING_MODEL)
    assert main(meta_args(meta, "--chunks", "--yes")) == 0
    out = capsys.readouterr().out
    later = sorted(meta.fake.sent_texts[pilot_sent:])
    assert later == expected_texts(meta.engine, "eval-financebench")
    assert any(t.startswith(label_for("3M_2018_10K") + "\n\n") for t in later)
    assert any(t.startswith(label_for("AMCOR_2023Q2_10Q") + "\n\n") for t in later)
    assert rows(meta.engine, EMBEDDING_MODEL) == small_before
    assert "large rows now: 14 of 14 chunks" in out and "small-model rows unchanged: yes" in out
    assert chunks_of(meta.engine, "eval-financebench", META_NAME) == chunks_of(
        meta.engine, "eval-financebench", EMBEDDING_MODEL
    )


def test_meta_running_it_again_sends_nothing(meta) -> None:
    main(meta_args(meta, "--pilot", "--yes"))
    main(meta_args(meta, "--chunks", "--yes"))
    sent, stored = len(meta.fake.requests), rows(meta.engine, META_NAME)
    assert main(meta_args(meta, "--chunks", "--yes")) == 0
    assert len(meta.fake.requests) == sent and rows(meta.engine, META_NAME) == stored


def test_meta_there_is_no_question_step(meta) -> None:
    with pytest.raises(SystemExit):
        main(meta_args(meta, "--questions", "--yes"))
    assert meta.built == [] and meta.fake.requests == []


@pytest.mark.parametrize("step", [[], ["--pilot", "--yes"], ["--chunks", "--yes"]])
def test_meta_a_document_without_a_label_stops_everything_before_anything_is_sent(
    meta, session, capsys, step
) -> None:
    add_corpus(session, "eval-financebench", {"report_final_v2": 1})
    assert main(meta_args(meta, *step)) == 2
    out = capsys.readouterr().out
    assert "report_final_v2" in out and "no label" in out
    assert meta.built == [] and meta.fake.requests == []
    assert rows(meta.engine, META_NAME) == []


def test_meta_a_document_without_a_label_does_not_matter_to_the_large_variant(
    tool, session, capsys
) -> None:
    add_corpus(session, "eval-financebench", {"report_final_v2": 1})  # no rule fits this name
    assert main(args(tool)) == 0  # row 7's variant never looks at labels
    assert "no label" not in capsys.readouterr().out


def test_meta_both_variants_can_sit_beside_each_other_and_neither_disturbs_the_other(
    meta,
) -> None:
    sessions, cache = meta.sessions, EmbeddingCache(meta.sessions)
    large = reembed_workspace(
        "eval-golden", sessions=sessions, embedder=FakeLarge(), cache=cache, cap_usd=1.0
    )
    assert large.chunks_stored == 5  # row 7's rows, made as before
    large_rows = rows(meta.engine, TARGET_MODEL)
    assert main(meta_args(meta, "--pilot", "--yes")) == 0
    assert rows(meta.engine, TARGET_MODEL) == large_rows  # row 7's rows: byte for byte the same
    assert len(rows(meta.engine, META_NAME, "eval-golden")) == 5
    assert reembed.missing_chunks(sessions, "eval-golden") == []  # nothing left for row 7
    assert reembed.missing_chunks(sessions, "eval-golden", reembed.META_VARIANT) == []
    assert len(reembed.missing_chunks(sessions, "eval-financebench")) == 9  # row 7 still has all
    assert len(reembed.missing_chunks(sessions, "eval-financebench", reembed.META_VARIANT)) == 9


def test_meta_the_label_is_part_of_the_cache_key_so_a_label_change_is_paid_for_again(meta) -> None:
    main(meta_args(meta, "--pilot", "--yes"))
    sent = len(meta.fake.sent_texts)
    meta.monkeypatch.setattr(reembed, "label_for", lambda name: label_for(name) + " X")
    with meta.engine.begin() as connection:  # as if the twins did not exist yet
        connection.execute(text("DELETE FROM chunks WHERE embedding_model = :m"), {"m": META_NAME})
    assert main(meta_args(meta, "--pilot", "--yes")) == 0
    assert len(meta.fake.sent_texts) - sent == 5  # a different text: nothing was found in the cache
