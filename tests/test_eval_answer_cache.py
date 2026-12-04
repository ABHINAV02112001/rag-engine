import json
from pathlib import Path

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from eval.answer_cache import (
    AnswerCache,
    BudgetExceeded,
    CachedAnswer,
    CachedPipeline,
    answer_cache_key,
    corpus_fingerprint,
)
from src.common.models import Chunk
from src.common.types import Answer, Citation, RetrievedChunk
from src.ingestion.chunking import EMBEDDING_MODEL
from tests.test_retrieval_vector import blend, unit
from tests.test_retrieval_vector import store as store_chunks

pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables

PARTS = {"pipeline": "naive", "answer_model": "m1", "k": 5}


def store(session: Session, **kwargs):
    kwargs.setdefault("model", EMBEDDING_MODEL)
    return store_chunks(session, **kwargs)


@pytest.fixture
def factory(engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


def fill(session: Session) -> list[int]:
    """Two stored chunks in workspace w1. Returns their database ids."""
    store(
        session,
        document="docA",
        chunks=[(unit(0), [3], "FIRST PASSAGE TEXT"), (blend(0, 1, 0.8), [4, 5], "SECOND PASSAGE")],
    )
    return list(session.scalars(select(Chunk.id).order_by(Chunk.id)))


class FakeInner:
    """A pipeline that costs money. It retrieves the two stored chunks."""

    name = "naive"

    def __init__(self, chunk_ids: list[int], cost: float | None = 0.004, error=None) -> None:
        self.chunk_ids, self.cost, self.error = chunk_ids, cost, error
        self.calls, self.spent = 0, 0.0

    def answer(self, question: str) -> Answer:
        self.calls += 1
        if self.cost is not None:
            self.spent += self.cost  # paid even if the answer then fails
        if self.error is not None:
            raise self.error
        chunks = [
            RetrievedChunk(
                document="docA", pages=[3], rank=1, chunk_id=self.chunk_ids[0], text="in memory"
            ),
            RetrievedChunk(
                document="docA", pages=[4, 5], rank=2, chunk_id=self.chunk_ids[1], text="in memory"
            ),
        ]
        return Answer(text=f"answer to {question}", abstained=False, chunks=chunks)

    def cost_so_far(self) -> float | None:
        return None if self.cost is None else self.spent


def cached_pipeline(
    inner, factory, tmp_path: Path, *, parts=None, cap=1.0, read_only=False, cache=None
) -> CachedPipeline:
    return CachedPipeline(
        inner,
        cache if cache is not None else AnswerCache(tmp_path / "answers.jsonl"),
        key_parts=parts or PARTS,
        fingerprint=corpus_fingerprint(factory, "w1", EMBEDDING_MODEL),
        session_factory=factory,
        workspace_id="w1",
        max_spend_usd=cap,
        read_only=read_only,
    )


# --- fingerprint and key --------------------------------------------------------------------


def test_the_fingerprint_changes_when_the_stored_documents_change(factory, session) -> None:
    empty = corpus_fingerprint(factory, "w1", EMBEDDING_MODEL)
    assert empty == "0:0:0"
    fill(session)
    one = corpus_fingerprint(factory, "w1", EMBEDDING_MODEL)
    assert one != empty and one == corpus_fingerprint(factory, "w1", EMBEDDING_MODEL)
    store(session, document="docB", chunks=[(unit(2), [1], "more")])
    assert corpus_fingerprint(factory, "w1", EMBEDDING_MODEL) != one


def test_the_fingerprint_is_per_workspace_and_per_embedding_model(factory, session) -> None:
    fill(session)
    assert corpus_fingerprint(factory, "w1", EMBEDDING_MODEL) != "0:0:0"
    assert corpus_fingerprint(factory, "other", EMBEDDING_MODEL) == "0:0:0"
    assert corpus_fingerprint(factory, "w1", "some-other-model") == "0:0:0"


def test_the_cache_key_reacts_to_every_part() -> None:
    base = answer_cache_key(PARTS, "1:1:1", "q?")
    assert base == answer_cache_key(dict(PARTS), "1:1:1", "q?")
    assert base != answer_cache_key({**PARTS, "answer_model": "m2"}, "1:1:1", "q?")
    assert base != answer_cache_key({**PARTS, "k": 6}, "1:1:1", "q?")
    assert base != answer_cache_key(PARTS, "2:1:1", "q?")
    assert base != answer_cache_key(PARTS, "1:1:1", "another?")


# --- the cache file -------------------------------------------------------------------------


def saved(text: str = "an answer") -> CachedAnswer:
    chunks = [{"document": "d", "pages": [1], "rank": 1, "chunk_id": 7}]
    return CachedAnswer(text, False, chunks, cost_usd=0.004, latency_seconds=1.5)


def test_answers_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    AnswerCache(path).put("k1", saved())
    again = AnswerCache(path)
    assert len(again) == 1 and again.get("k1") == saved()
    assert again.get("nope") is None


def test_a_half_written_last_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    AnswerCache(path).put("k1", saved())
    with path.open("a", encoding="utf-8") as f:
        f.write('{"key": "k2", "text": "cut off here')  # a crash in the middle of a write
    assert len(AnswerCache(path)) == 1


# --- reusing answers ------------------------------------------------------------------------


def test_the_second_ask_is_served_from_the_cache_with_its_passages(
    factory, session, tmp_path
) -> None:
    ids = fill(session)
    inner = FakeInner(ids)
    pipeline = cached_pipeline(inner, factory, tmp_path)

    first = pipeline.answer("q?")
    second = pipeline.answer("q?")
    assert inner.calls == 1  # the second answer cost nothing
    assert second.text == first.text and second.abstained is first.abstained
    assert [(c.document, c.pages, c.rank, c.chunk_id) for c in second.chunks] == [
        (c.document, c.pages, c.rank, c.chunk_id) for c in first.chunks
    ]
    # The passages come back from the database, not from the cache file.
    assert [c.text for c in second.chunks] == ["FIRST PASSAGE TEXT", "SECOND PASSAGE"]
    assert (pipeline.cache_hits, pipeline.cache_misses) == (1, 1)


def test_a_reused_answer_reports_its_original_cost_but_spends_nothing(
    factory, session, tmp_path
) -> None:
    pipeline = cached_pipeline(FakeInner(fill(session)), factory, tmp_path)
    pipeline.answer("q?")
    before = pipeline.cost_so_far()
    pipeline.answer("q?")
    assert before == pytest.approx(0.004)
    assert pipeline.cost_so_far() == pytest.approx(0.008)  # counted for comparisons
    assert pipeline.spent_this_run == pytest.approx(0.004)  # but only one was paid for


def test_latency_is_remembered_with_the_answer(factory, session, tmp_path) -> None:
    cache = AnswerCache(tmp_path / "a.jsonl")
    pipeline = cached_pipeline(FakeInner(fill(session)), factory, tmp_path, cache=cache)
    pipeline.answer("q?")
    measured = pipeline.last_latency_seconds
    assert measured is not None and measured >= 0
    pipeline.answer("q?")
    assert pipeline.last_latency_seconds == pytest.approx(measured, abs=1e-3)  # the original


def test_a_failed_question_leaves_no_stale_latency_and_no_cache_entry(
    factory, session, tmp_path
) -> None:
    ids = fill(session)
    good = cached_pipeline(FakeInner(ids), factory, tmp_path)
    good.answer("first?")
    broken = cached_pipeline(
        FakeInner(ids, error=RuntimeError("boom")),
        factory,
        tmp_path,
        cache=AnswerCache(tmp_path / "x.jsonl"),
    )
    with pytest.raises(RuntimeError):
        broken.answer("second?")
    assert broken.last_latency_seconds is None and len(broken._cache) == 0


def test_answers_are_reused_after_a_restart(factory, session, tmp_path) -> None:
    ids = fill(session)
    cached_pipeline(FakeInner(ids), factory, tmp_path).answer("q?")
    inner = FakeInner(ids)
    restarted = cached_pipeline(inner, factory, tmp_path)  # a fresh cache object from the same file
    restarted.answer("q?")
    assert inner.calls == 0 and restarted.cache_hits == 1


def test_different_questions_and_settings_never_share_an_answer(factory, session, tmp_path) -> None:
    ids = fill(session)
    inner = FakeInner(ids)
    cache = AnswerCache(tmp_path / "a.jsonl")
    cached_pipeline(inner, factory, tmp_path, cache=cache).answer("q?")
    cached_pipeline(inner, factory, tmp_path, cache=cache).answer("another?")
    cached_pipeline(
        inner, factory, tmp_path, cache=cache, parts={**PARTS, "answer_model": "m2"}
    ).answer("q?")
    assert inner.calls == 3


def test_a_changed_document_set_invalidates_old_answers(factory, session, tmp_path) -> None:
    ids = fill(session)
    cache = AnswerCache(tmp_path / "a.jsonl")
    cached_pipeline(FakeInner(ids), factory, tmp_path, cache=cache).answer("q?")
    store(session, document="docB", chunks=[(unit(2), [1], "a new document arrives")])
    inner = FakeInner(ids)
    cached_pipeline(inner, factory, tmp_path, cache=cache).answer("q?")  # new fingerprint
    assert inner.calls == 1


def test_an_answer_whose_passages_were_deleted_is_recomputed(factory, session, tmp_path) -> None:
    ids = fill(session)
    inner = FakeInner(ids)
    pipeline = cached_pipeline(inner, factory, tmp_path)
    pipeline.answer("q?")
    with factory() as s, s.begin():
        s.execute(delete(Chunk).where(Chunk.id == ids[1]))
    pipeline.answer("q?")  # the saved answer points at a passage that no longer exists
    assert (inner.calls, pipeline.cache_hits, pipeline.cache_misses) == (2, 0, 2)


def test_the_cache_file_holds_answers_and_ids_but_no_passage_text(
    factory, session, tmp_path
) -> None:
    cache = AnswerCache(tmp_path / "a.jsonl")
    cached_pipeline(FakeInner(fill(session)), factory, tmp_path, cache=cache).answer("q?")
    saved_text = (tmp_path / "a.jsonl").read_text(encoding="utf-8")
    assert "PASSAGE" not in saved_text and "in memory" not in saved_text
    row = json.loads(saved_text)
    assert row["text"] == "answer to q?" and [c["chunk_id"] for c in row["chunks"]] == fill_ids(
        session
    )


def fill_ids(session: Session) -> list[int]:
    return list(session.scalars(select(Chunk.id).order_by(Chunk.id)))


# --- a dry run must not save pretend answers ------------------------------------------------


def test_a_read_only_pipeline_saves_nothing_but_still_serves_saved_answers(
    factory, session, tmp_path
) -> None:
    ids = fill(session)
    cached_pipeline(FakeInner(ids), factory, tmp_path).answer("known?")
    path = tmp_path / "answers.jsonl"
    size = path.stat().st_size

    inner = FakeInner(ids)
    dry = cached_pipeline(inner, factory, tmp_path, read_only=True)
    dry.answer("known?")  # served from the file
    dry.answer("new?")  # computed, but not saved
    assert (dry.cache_hits, dry.cache_misses, inner.calls) == (1, 1, 1)
    assert path.stat().st_size == size


# --- the spending cap -----------------------------------------------------------------------


def test_the_cap_stops_the_next_paid_answer_but_not_free_ones(factory, session, tmp_path) -> None:
    ids = fill(session)
    pipeline = cached_pipeline(FakeInner(ids, cost=0.004), factory, tmp_path, cap=0.005)
    pipeline.answer("one?")  # spent 0.004: under the cap
    pipeline.answer("two?")  # spent 0.008: now over it
    with pytest.raises(BudgetExceeded):
        pipeline.answer("three?")
    pipeline.answer("one?")  # a saved answer costs nothing, so it is still served
    assert pipeline.spent_this_run == pytest.approx(0.008)


def test_a_zero_cap_allows_no_paid_answer(factory, session, tmp_path) -> None:
    pipeline = cached_pipeline(FakeInner(fill(session)), factory, tmp_path, cap=0.0)
    with pytest.raises(BudgetExceeded):
        pipeline.answer("q?")


def test_money_spent_on_a_failing_answer_still_counts_toward_the_cap(
    factory, session, tmp_path
) -> None:
    inner = FakeInner(fill(session), cost=0.004, error=RuntimeError("model call failed"))
    pipeline = cached_pipeline(inner, factory, tmp_path, cap=0.003)
    with pytest.raises(RuntimeError):
        pipeline.answer("q?")
    assert pipeline.spent_this_run == pytest.approx(0.004)
    with pytest.raises(BudgetExceeded):
        pipeline.answer("again?")


def test_an_unknown_cost_is_reported_as_unknown(factory, session, tmp_path) -> None:
    pipeline = cached_pipeline(FakeInner(fill(session), cost=None), factory, tmp_path)
    pipeline.answer("q?")
    assert pipeline.cost_so_far() is None and pipeline.spent_this_run == 0.0


# --- cited answers (row 10) -----------------------------------------------------------------


class CitedInner(FakeInner):
    """A paid pipeline whose answers carry citations, or a parse failure."""

    def __init__(self, chunk_ids, *, parse_failed=False) -> None:
        super().__init__(chunk_ids)
        self.parse_failed = parse_failed

    def answer(self, question: str) -> Answer:
        answer = super().answer(question)
        citations = [Citation(claim="c", source=1, page=3, chunk_id=self.chunk_ids[0], valid=True)]
        return answer.model_copy(
            update={
                "citations": [] if self.parse_failed else citations,
                "parse_failed": self.parse_failed,
            }
        )


@pytest.mark.parametrize("parse_failed", [False, True])
def test_citations_and_parse_failures_come_back_from_the_cache(
    factory, session, tmp_path, parse_failed
) -> None:
    ids = fill(session)
    inner = CitedInner(ids, parse_failed=parse_failed)
    first = cached_pipeline(inner, factory, tmp_path).answer("q?")
    again = cached_pipeline(CitedInner(ids), factory, tmp_path, cap=0.0).answer("q?")  # no money
    assert inner.calls == 1
    assert again.citations == first.citations and again.parse_failed is parse_failed
    if not parse_failed:
        assert again.citations[0].chunk_id == ids[0] and again.citations[0].valid


def test_rows_written_before_row_10_still_load_and_keep_their_form(factory, session, tmp_path):
    ids = fill(session)
    cached_pipeline(FakeInner(ids), factory, tmp_path).answer("q?")
    (row,) = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert "citations" not in row and "parse_failed" not in row  # an old-style row, unchanged
    again = cached_pipeline(FakeInner(ids), factory, tmp_path, cap=0.0).answer("q?")
    assert again.citations == [] and again.parse_failed is False
