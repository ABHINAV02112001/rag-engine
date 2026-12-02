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
from src.ingestion.embedder import LARGE_EMBEDDING_MODEL, EmbeddingError, EmbeddingResult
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

    def __init__(self, *, scale: float = 1.0, bill: float = 1.0, fail_on_request=None) -> None:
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
