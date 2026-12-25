"""The reranker: windows, scoring, ordering, and the candidates it is given.

Every test here uses a fake tokenizer and a fake scorer, so the suite never loads the 1.1 GB
model. One test at the end uses the real model and is skipped unless RERANKER_REAL_TEST=1.
"""

import math
import os
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from eval.experiments import rerank
from eval.experiments.rerank import (
    CANDIDATES,
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    SPECIAL_TOKENS,
    TOP_K,
    RerankerUnavailable,
    WindowedReranker,
    plan_windows,
    rerank_hits,
    rerank_search,
)
from src.retrieval.vector import SearchHit
from tests.conftest import needs_package
from tests.test_retrieval_vector import MODEL, blend, unit
from tests.test_retrieval_vector import store as store_chunks

QUERY = unit(0)


# --- fakes ------------------------------------------------------------------------------------


class WordTokenizer:
    """One token per word. 't12' is token 12 and 'q3' is token 1,000,003: easy to read in a test."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False  # windows are cut before special tokens are added
        return [int(w[1:]) + (1_000_000 if w[0] == "q" else 0) for w in text.split()]


class RecordingScorer:
    """Scores each (question tokens, window tokens) pair with ``fn`` and remembers every pair."""

    def __init__(self, fn=None) -> None:
        self.fn = fn or (lambda q, p: float(p[0]) if p else 0.0)  # by the window's first token
        self.pairs: list[tuple[list[int], list[int]]] = []

    def score_pairs(self, pairs) -> list[float]:
        self.pairs.extend((list(q), list(p)) for q, p in pairs)
        return [self.fn(list(q), list(p)) for q, p in pairs]


def words(start: int, count: int, prefix: str = "t") -> str:
    return " ".join(f"{prefix}{i}" for i in range(start, start + count))


def make(scorer: RecordingScorer | None = None) -> tuple[WindowedReranker, RecordingScorer]:
    scorer = scorer or RecordingScorer()
    return WindowedReranker(WordTokenizer(), scorer), scorer


# --- the settings fixed for row 6 ------------------------------------------------------------


def test_the_settings_are_the_ones_fixed_before_any_run() -> None:
    assert MODEL_NAME == "BAAI/bge-reranker-base"
    assert MODEL_REVISION == "2cfc18c9415c912f9d8155881c133215df768a70"
    assert (CANDIDATES, TOP_K, MAX_LENGTH, SPECIAL_TOKENS) == (30, 5, 512, 4)


# --- the windows ------------------------------------------------------------------------------


def test_a_passage_that_fits_is_one_window() -> None:
    assert plan_windows(12, 100) == [(0, 100)]
    assert plan_windows(12, 496) == [(0, 496)]  # 12 + 496 + 4 = 512: exactly full


def test_a_longer_passage_is_its_first_and_its_last_window() -> None:
    assert plan_windows(12, 497) == [(0, 496), (1, 497)]
    assert plan_windows(12, 900) == [(0, 496), (404, 900)]


def test_an_empty_passage_is_one_empty_window() -> None:
    assert plan_windows(12, 0) == [(0, 0)]


@pytest.mark.parametrize("question", [0, 1, 12, 60, 200, 507])
@pytest.mark.parametrize("passage", [0, 1, 100, 495, 496, 497, 800, 1000, 5000])
def test_a_window_never_goes_over_512_tokens_with_the_question_and_special_tokens(
    question: int, passage: int
) -> None:
    for start, end in plan_windows(question, passage):
        assert 0 <= start <= end <= passage
        assert question + (end - start) + SPECIAL_TOKENS <= 512


def test_a_question_too_long_to_leave_room_for_the_passage_is_refused() -> None:
    assert plan_windows(507, 10) == [(0, 1), (9, 10)]  # one token of room: still allowed
    with pytest.raises(ValueError):
        plan_windows(508, 10)  # 508 + 4 = 512: no room left at all


def test_the_windows_cover_the_two_ends_and_may_leave_the_middle_unseen() -> None:
    # A known limit of the fixed rule: of 1,100 tokens, 108 in the middle are never read.
    first, last = plan_windows(12, 1100)
    assert first == (0, 496) and last == (604, 1100)
    assert last[0] - first[1] == 108


# --- scoring through the windows --------------------------------------------------------------


def test_a_short_chunk_is_scored_once() -> None:
    reranker, scorer = make()
    assert reranker.score(words(0, 12, "q"), [words(0, 300)]) == [0.0]
    assert len(scorer.pairs) == 1
    assert scorer.pairs[0][1] == list(range(300))


def test_a_long_chunk_is_scored_twice_on_its_first_and_its_last_tokens() -> None:
    reranker, scorer = make()
    reranker.score(words(0, 12, "q"), [words(0, 800)])
    (_, first), (_, last) = scorer.pairs
    assert first == list(range(0, 496))
    assert last == list(range(800 - 496, 800))


def test_the_higher_of_the_two_window_scores_is_kept() -> None:
    reranker, _ = make()  # default: a window scores its first token id, so the last window wins
    assert reranker.score(words(0, 12, "q"), [words(0, 800)]) == [304.0]
    reranker, _ = make(RecordingScorer(lambda q, p: -float(p[0])))  # now the first window wins
    assert reranker.score(words(0, 12, "q"), [words(0, 800)]) == [0.0]


def test_a_score_belongs_to_its_passage_whatever_the_mix_of_short_and_long() -> None:
    reranker, scorer = make(RecordingScorer(lambda q, p: float(len(p))))
    scores = reranker.score(
        words(0, 12, "q"), [words(0, 50), words(0, 900), words(0, 10), words(0, 496)]
    )
    assert scores == [50.0, 496.0, 10.0, 496.0]  # input order, one score each
    assert len(scorer.pairs) == 1 + 2 + 1 + 1


def test_every_pair_sent_to_the_scorer_fits_in_512_tokens() -> None:
    reranker, scorer = make()
    for question in (3, 40, 300):
        scorer.pairs.clear()
        reranker.score(words(0, question, "q"), [words(0, n) for n in (1, 200, 495, 700, 3000)])
        assert scorer.pairs
        for q, window in scorer.pairs:
            assert len(q) + len(window) + SPECIAL_TOKENS <= 512


def test_no_passages_means_no_scoring() -> None:
    reranker, scorer = make()
    assert reranker.score("q1", []) == []
    assert scorer.pairs == []


def test_the_question_is_encoded_once_per_call_and_sent_whole() -> None:
    reranker, scorer = make()
    reranker.score(words(0, 7, "q"), [words(0, 600)])
    assert all(q == [1_000_000 + i for i in range(7)] for q, _ in scorer.pairs)


def test_a_scorer_that_answers_the_wrong_number_of_times_is_an_error() -> None:
    class Short(RecordingScorer):
        def score_pairs(self, pairs):
            return super().score_pairs(pairs)[:-1]

    reranker, _ = make(Short())
    with pytest.raises(ValueError):
        reranker.score(words(0, 3, "q"), [words(0, 10), words(0, 20)])


# --- ordering ---------------------------------------------------------------------------------


def hit(chunk_id: int, text: str = "", rank: int = 1) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document="d",
        pages=(1,),
        text=text or f"c{chunk_id}",
        distance=0.1,
        rank=rank,
    )


class FakeReranker:
    """Scores passage text 'c<number>' with a function of the number. Remembers every call."""

    def __init__(self, fn=None) -> None:
        self.fn = fn or (lambda n: float(n))
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, question: str, passages) -> list[float]:
        self.calls.append((question, list(passages)))
        return [self.fn(int(p[1:])) for p in passages]


def test_the_best_scores_come_first_and_are_ranked_from_one() -> None:
    hits = [hit(i, rank=i) for i in (1, 2, 3, 4, 5, 6, 7)]
    top = rerank_hits(FakeReranker(), "q", hits, k=3)
    assert [h.chunk_id for h in top] == [7, 6, 5]
    assert [h.rank for h in top] == [1, 2, 3]


def test_equal_scores_are_ordered_by_chunk_id() -> None:
    hits = [hit(9, rank=1), hit(4, rank=2), hit(7, rank=3), hit(2, rank=4)]
    top = rerank_hits(FakeReranker(lambda n: 1.0), "q", hits, k=4)
    assert [h.chunk_id for h in top] == [2, 4, 7, 9]  # not the vector order 9, 4, 7, 2
    mixed = rerank_hits(FakeReranker(lambda n: 5.0 if n in (7, 4) else 0.0), "q", hits, k=4)
    assert [h.chunk_id for h in mixed] == [4, 7, 2, 9]


def test_fewer_candidates_than_k_gives_them_all() -> None:
    assert [h.chunk_id for h in rerank_hits(FakeReranker(), "q", [hit(1), hit(2)], k=5)] == [2, 1]
    assert rerank_hits(FakeReranker(), "q", [], k=5) == []


def test_a_hit_keeps_everything_but_its_rank_and_a_non_finite_score_is_refused() -> None:
    (top,) = rerank_hits(FakeReranker(), "q", [hit(3, "c3", rank=9)], k=1)
    assert (top.chunk_id, top.text, top.distance, top.pages, top.rank) == (3, "c3", 0.1, (1,), 1)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            rerank_hits(FakeReranker(lambda n, bad=bad: bad), "q", [hit(1)], k=1)


def test_the_reranker_gets_the_question_and_the_passages_in_vector_order() -> None:
    fake = FakeReranker()
    rerank_hits(fake, "the question", [hit(5, rank=1), hit(2, rank=2)], k=2)
    assert fake.calls == [("the question", ["c5", "c2"])]


# --- candidates come from plain vector search -------------------------------------------------


def fill_forty(session: Session) -> None:
    """40 chunks, chunk i the i-th closest to the question; and one far closer, in another place."""
    chunks = [(blend(0, i, 0.99 - 0.02 * i), [i], f"c{i}") for i in range(1, 41)]
    store_chunks(session, chunks=chunks)
    store_chunks(session, workspace="w2", chunks=[(unit(0), [1], "c999")])
    store_chunks(session, model="model-b", chunks=[(unit(0), [1], "c998")])


def test_only_the_top_30_vector_candidates_are_reranked(session: Session) -> None:
    fill_forty(session)
    fake = FakeReranker()
    result = rerank_search(
        session,
        reranker=fake,
        workspace_id="w1",
        question="q",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    ((_, passages),) = fake.calls
    assert passages == [f"c{i}" for i in range(1, 31)]  # 30, in vector order; c31..c40 never seen
    assert "c999" not in passages and "c998" not in passages  # other workspace, other model
    assert result.candidates == 30


def test_a_candidate_far_down_the_vector_list_can_be_promoted(session: Session) -> None:
    fill_forty(session)
    result = rerank_search(
        session,
        reranker=FakeReranker(),  # the higher the number, the better: c30 is the last candidate
        workspace_id="w1",
        question="q",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert [h.text for h in result.hits] == ["c30", "c29", "c28", "c27", "c26"]
    assert [h.rank for h in result.hits] == [1, 2, 3, 4, 5]
    assert result.seconds >= 0.0


def test_the_vector_order_is_kept_when_the_reranker_has_no_opinion(session: Session) -> None:
    fill_forty(session)
    result = rerank_search(
        session,
        reranker=FakeReranker(lambda n: 0.0),  # all equal: ties by chunk id, which is vector order
        workspace_id="w1",
        question="q",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert [h.text for h in result.hits] == ["c1", "c2", "c3", "c4", "c5"]


def test_a_workspace_without_documents_gives_nothing_and_asks_the_reranker_nothing(
    session: Session,
) -> None:
    fake = FakeReranker()
    result = rerank_search(
        session,
        reranker=fake,
        workspace_id="empty",
        question="q",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert result.hits == [] and result.candidates == 0 and fake.calls == []


def test_a_workspace_and_a_model_are_required() -> None:
    for kwargs in ({"workspace_id": ""}, {"embedding_model": ""}, {"question": " "}):
        args = {
            "reranker": FakeReranker(),
            "workspace_id": "w1",
            "question": "q",
            "query_embedding": QUERY,
            "embedding_model": MODEL,
            **kwargs,
        }
        with pytest.raises(ValueError):
            rerank_search(None, **args)  # type: ignore[arg-type]  # refused before any query


# --- the real model scorer, with a fake model (needs torch, never the 1.1 GB weights) ---------


class FakeModel:
    """Stands in for the model: logit = the second input id (the first question token)."""

    def __init__(self) -> None:
        self.batches: list[tuple[int, int]] = []
        self.inference_mode: list[bool] = []

    def __call__(self, input_ids, attention_mask):
        import torch

        self.batches.append(tuple(input_ids.shape))
        self.inference_mode.append(torch.is_inference_mode_enabled())
        assert attention_mask.shape == input_ids.shape
        logits = input_ids[:, 1].to(torch.float32).unsqueeze(1)
        return SimpleNamespace(logits=logits)


def bge_scorer(batch_size: int = 16):
    needs_package("torch")
    model = FakeModel()
    return rerank.BgeScorer(model, cls_id=0, sep_id=2, pad_id=1, batch_size=batch_size), model


def test_the_scorer_lays_a_pair_out_with_four_special_tokens_and_pads_the_rest() -> None:
    needs_package("torch")
    import torch

    scorer, model = bge_scorer()
    seen = {}

    def spy(input_ids, attention_mask):
        seen["ids"], seen["mask"] = input_ids.clone(), attention_mask.clone()
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 1))

    scorer._model = spy
    scorer.score_pairs([([10, 11], [20, 21, 22]), ([30], [40])])
    assert seen["ids"].tolist() == [
        [0, 10, 11, 2, 2, 20, 21, 22, 2],  # <s> q </s></s> p </s>
        [0, 30, 2, 2, 40, 2, 1, 1, 1],  # padded with the pad id (1)
    ]
    assert seen["mask"].tolist() == [[1] * 9, [1] * 6 + [0] * 3]


def test_the_scores_come_back_in_the_order_of_the_pairs_whatever_the_batching() -> None:
    scorer, model = bge_scorer(batch_size=2)
    pairs = [([100 + i], [7] * length) for i, length in enumerate((5, 1, 9, 3, 7))]
    assert scorer.score_pairs(pairs) == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert sum(b[0] for b in model.batches) == 5
    assert max(b[0] for b in model.batches) == 2  # never more than the batch size


def test_the_scorer_runs_without_gradients_and_handles_no_pairs() -> None:
    scorer, model = bge_scorer()
    assert scorer.score_pairs([]) == [] and model.batches == []
    scorer.score_pairs([([5], [6])])
    assert model.inference_mode == [True]


def test_the_scorer_refuses_a_pair_longer_than_the_model_can_read() -> None:
    scorer, _ = bge_scorer()
    with pytest.raises(ValueError):
        scorer.score_pairs([([1] * 300, [2] * 300)])


def test_a_model_that_is_not_in_the_local_cache_gives_a_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    needs_package("transformers")
    import transformers

    def missing(*args, **kwargs):
        raise OSError("not in the cache")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", missing)
    with pytest.raises(RerankerUnavailable) as raised:
        rerank.load_bge_reranker()
    assert MODEL_REVISION in str(raised.value) and "snapshot_download" in str(raised.value)


# --- the real model: only when asked for -------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("RERANKER_REAL_TEST") != "1",
    reason="needs the 1.1 GB reranker model; set RERANKER_REAL_TEST=1 to run it",
)
def test_the_real_model_ranks_a_relevant_passage_above_an_unrelated_one() -> None:
    reranker = rerank.load_bge_reranker()
    seen: list[tuple[list[int], list[int]]] = []
    inner = reranker._scorer
    original = inner.score_pairs

    def spy(pairs):
        pairs = [(list(q), list(p)) for q, p in pairs]
        seen.extend(pairs)
        return original(pairs)

    inner.score_pairs = spy
    question = "What was the net revenue of the company in fiscal 2022?"
    relevant = "Net revenue for fiscal 2022 was 5.2 billion dollars, up 8 percent."
    unrelated = "The cafeteria serves lunch between noon and two in the afternoon."
    long_text = "The company reported results for the year. " * 200  # well over 512 tokens
    scores = reranker.score(question, [unrelated, relevant, long_text])
    assert scores[1] > scores[0]
    assert len(seen) == 1 + 1 + 2  # two short passages once, the long one twice
    assert reranker._tokenizer.num_special_tokens_to_add(pair=True) == SPECIAL_TOKENS
    for q, window in seen:
        assert len(q) + len(window) + SPECIAL_TOKENS <= 512
