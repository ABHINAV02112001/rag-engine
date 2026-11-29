import pytest

from eval.metrics import (
    QuestionResult,
    recall_at_k,
    reciprocal_rank,
    summarize,
    summarize_by,
    top_k_chunks,
)
from src.common.types import RetrievedChunk


def chunk(document: str, pages: list[int], rank: int) -> RetrievedChunk:
    return RetrievedChunk(document=document, pages=pages, rank=rank)


# Rank 1: right document, wrong page. Rank 2: right page. Rank 3: right page, wrong document.
CHUNKS = [chunk("A", [2], 1), chunk("A", [5], 2), chunk("B", [5], 3)]


def test_top_k_orders_by_rank_and_cuts_off() -> None:
    shuffled = [CHUNKS[2], CHUNKS[0], CHUNKS[1]]
    assert [c.rank for c in top_k_chunks(shuffled, 2)] == [1, 2]


def test_recall_counts_expected_pages_found() -> None:
    # Expected pages 5 and 9 of document A: only page 5 is found (at rank 2).
    assert recall_at_k("A", [5, 9], CHUNKS, k=5) == 0.5


def test_recall_is_zero_when_cutoff_is_too_small() -> None:
    assert recall_at_k("A", [5], CHUNKS, k=1) == 0.0


def test_recall_ignores_the_wrong_document() -> None:
    assert recall_at_k("A", [5], [chunk("B", [5], 1)], k=5) == 0.0


def test_one_chunk_covering_several_expected_pages() -> None:
    assert recall_at_k("A", [5, 6], [chunk("A", [4, 5, 6], 1)], k=5) == 1.0


def test_recall_with_no_chunks_is_zero() -> None:
    assert recall_at_k("A", [5], [], k=5) == 0.0


def test_reciprocal_rank_uses_first_hit() -> None:
    assert reciprocal_rank("A", [5], CHUNKS, k=5) == 0.5


def test_reciprocal_rank_of_a_rank_three_hit() -> None:
    chunks = [chunk("A", [1], 1), chunk("A", [2], 2), chunk("A", [7], 3)]
    assert reciprocal_rank("A", [7], chunks, k=5) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_outside_the_cutoff() -> None:
    chunks = [chunk("A", [1], 1), chunk("A", [2], 2), chunk("A", [7], 3)]
    assert reciprocal_rank("A", [7], chunks, k=2) == 0.0


def test_metrics_reject_empty_expected_pages() -> None:
    with pytest.raises(ValueError):
        recall_at_k("A", [], CHUNKS, k=5)
    with pytest.raises(ValueError):
        reciprocal_rank("A", [], CHUNKS, k=5)


def result(**overrides) -> QuestionResult:
    base = {
        "id": "q",
        "dataset": "golden",
        "document": "A",
        "type": "single_fact",
        "is_unanswerable": False,
        "abstained": False,
        "answer_text": "x",
        "retrieved": [],
        "recall": 1.0,
        "reciprocal_rank": 1.0,
    }
    base.update(overrides)
    return QuestionResult(**base)


def test_summary_averages_over_answerable_questions_only() -> None:
    results = [
        result(id="a", recall=1.0, reciprocal_rank=1.0),
        result(id="b", recall=0.5, reciprocal_rank=0.5),
        result(
            id="u", is_unanswerable=True, type="unanswerable", recall=None, reciprocal_rank=None
        ),
    ]
    summary = summarize(results)
    assert summary["n_answerable"] == 2
    assert summary["n_unanswerable"] == 1
    assert summary["recall_at_k"] == 0.75
    assert summary["mrr"] == 0.75


def test_abstention_rates_are_split_by_answerability() -> None:
    results = [
        result(id="a", abstained=True),
        result(id="b", abstained=False),
        result(id="u1", is_unanswerable=True, type="unanswerable", abstained=True, recall=None),
        result(id="u2", is_unanswerable=True, type="unanswerable", abstained=False, recall=None),
    ]
    summary = summarize(results)
    assert summary["false_abstain_rate_on_answerable"] == 0.5
    assert summary["abstain_rate_on_unanswerable"] == 0.5


def test_correct_rate_is_none_when_the_judge_did_not_run() -> None:
    assert summarize([result()])["correct_rate_on_answerable"] is None


def test_correct_rate_when_judged() -> None:
    results = [
        result(id="a", judged=True, correct=True),
        result(id="b", judged=True, correct=False),
        result(id="c", abstained=True, correct=False),
    ]
    summary = summarize(results)
    assert summary["correct_rate_on_answerable"] == pytest.approx(0.3333, abs=1e-4)
    assert summary["n_judge_calls"] == 2


def test_summary_of_nothing_has_no_scores() -> None:
    summary = summarize([])
    assert summary["recall_at_k"] is None
    assert summary["abstain_rate_on_unanswerable"] is None


def test_summarize_by_groups_results() -> None:
    results = [result(id="a", dataset="golden"), result(id="b", dataset="financebench")]
    grouped = summarize_by(results, lambda r: r.dataset)
    assert set(grouped) == {"golden", "financebench"}
    assert grouped["golden"]["n_questions"] == 1


def test_correct_rate_among_judged_ignores_answers_the_judge_never_saw() -> None:
    results = [
        result(id="a", judged=True, correct=True),
        result(id="b", judged=True, correct=False),
        result(id="c", abstained=True, correct=False),  # marked wrong without a judge call
    ]
    assert summarize(results)["correct_rate_among_judged"] == 0.5


def test_correct_rate_among_judged_is_none_when_nothing_was_judged() -> None:
    assert summarize([result()])["correct_rate_among_judged"] is None


def test_faithfulness_rate_counts_only_the_answers_that_were_checked() -> None:
    results = [
        result(id="a", faithful=True),
        result(id="b", faithful=False),
        result(id="c", faithful=True),
        result(id="d"),  # an abstention, or no passage text: not checked
    ]
    summary = summarize(results)
    assert summary["faithfulness_rate"] == pytest.approx(0.6667, abs=1e-4)
    assert summary["n_faithfulness_checks"] == 3


def test_faithfulness_is_none_when_nothing_was_checked() -> None:
    summary = summarize([result()])
    assert summary["faithfulness_rate"] is None and summary["n_faithfulness_checks"] == 0


def test_latency_and_cost_are_averaged_and_summed() -> None:
    results = [
        result(id="a", latency_seconds=1.0, cost_usd=0.004),
        result(id="b", latency_seconds=3.0, cost_usd=0.006),
        result(id="c"),  # a pipeline that does not report them
    ]
    summary = summarize(results)
    assert summary["mean_latency_seconds"] == 2.0
    assert summary["mean_cost_usd_per_question"] == pytest.approx(0.005)
    assert summary["total_cost_usd"] == pytest.approx(0.01)


def test_cost_is_none_when_the_pipeline_does_not_report_it() -> None:
    summary = summarize([result()])
    assert summary["total_cost_usd"] is None and summary["mean_cost_usd_per_question"] is None
