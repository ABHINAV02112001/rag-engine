"""Retrieval, abstention and correctness metrics, plus grouping of results."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from src.common.types import RetrievedChunk


def top_k_chunks(chunks: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
    """The chunks ranked 1..k, best first."""
    return sorted((c for c in chunks if c.rank <= k), key=lambda c: c.rank)


def recall_at_k(
    document: str, expected_pages: list[int], chunks: list[RetrievedChunk], k: int
) -> float:
    """Fraction of the expected pages covered by the top-k chunks from the right document."""
    expected = set(expected_pages)
    if not expected:
        raise ValueError("recall needs at least one expected page")
    found: set[int] = set()
    for chunk in top_k_chunks(chunks, k):
        if chunk.document == document:
            found |= expected & set(chunk.pages)
    return len(found) / len(expected)


def reciprocal_rank(
    document: str, expected_pages: list[int], chunks: list[RetrievedChunk], k: int
) -> float:
    """1 / rank of the first top-k chunk that hits an expected page, or 0 if none does."""
    expected = set(expected_pages)
    if not expected:
        raise ValueError("reciprocal rank needs at least one expected page")
    for chunk in top_k_chunks(chunks, k):
        if chunk.document == document and expected & set(chunk.pages):
            return 1.0 / chunk.rank
    return 0.0


class QuestionResult(BaseModel):
    """Everything recorded about one question in one run."""

    id: str
    dataset: str
    document: str
    type: str
    is_unanswerable: bool
    abstained: bool
    answer_text: str
    retrieved: list[RetrievedChunk]
    # Retrieval scores. None for unanswerable questions.
    recall: float | None = None
    reciprocal_rank: float | None = None
    # Judge results. correct is None when the judge was off.
    judged: bool = False
    correct: bool | None = None
    judge_reason: str | None = None
    # Faithfulness: is every claim in the answer supported by the passages it was shown?
    # None when it was not checked (judge off, an abstention, or no passage text available).
    faithful: bool | None = None
    faithfulness_reason: str | None = None
    # How long the pipeline took, and what it spent (None if the pipeline does not report it).
    latency_seconds: float | None = None
    cost_usd: float | None = None
    # Name of the exception type if the pipeline crashed on this question.
    error: str | None = None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _mean_precise(values: list[float]) -> float | None:
    """A mean for small dollar amounts, which need more than four decimals."""
    return round(sum(values) / len(values), 6) if values else None


def _sum_precise(values: list[float]) -> float | None:
    return round(sum(values), 6) if values else None


def summarize(results: list[QuestionResult]) -> dict[str, Any]:
    """Summary scores for a list of results."""
    answerable = [r for r in results if not r.is_unanswerable]
    unanswerable = [r for r in results if r.is_unanswerable]
    judged_all = bool(answerable) and all(r.correct is not None for r in answerable)
    return {
        "n_questions": len(results),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_errors": sum(r.error is not None for r in results),
        "recall_at_k": _mean([r.recall for r in answerable if r.recall is not None]),
        "mrr": _mean([r.reciprocal_rank for r in answerable if r.reciprocal_rank is not None]),
        "abstain_rate_on_unanswerable": _mean([float(r.abstained) for r in unanswerable]),
        "false_abstain_rate_on_answerable": _mean([float(r.abstained) for r in answerable]),
        "correct_rate_on_answerable": (
            _mean([float(bool(r.correct)) for r in answerable]) if judged_all else None
        ),
        "n_judge_calls": sum(r.judged for r in results),
        # Of the answers the judge actually saw, the share it accepted. Near 1.0 for correct
        # answers and near 0.0 for deliberately wrong ones.
        "correct_rate_among_judged": _mean([float(bool(r.correct)) for r in results if r.judged]),
        # Of the answers whose faithfulness was checked, the share fully supported by their
        # passages. Abstentions make no claims, so they are not checked.
        "faithfulness_rate": _mean(
            [float(bool(r.faithful)) for r in results if r.faithful is not None]
        ),
        "n_faithfulness_checks": sum(r.faithful is not None for r in results),
        "mean_latency_seconds": _mean(
            [r.latency_seconds for r in results if r.latency_seconds is not None]
        ),
        "mean_cost_usd_per_question": _mean_precise(
            [r.cost_usd for r in results if r.cost_usd is not None]
        ),
        "total_cost_usd": _sum_precise([r.cost_usd for r in results if r.cost_usd is not None]),
    }


def summarize_by(
    results: list[QuestionResult], key: Callable[[QuestionResult], str]
) -> dict[str, dict[str, Any]]:
    """Summaries grouped by a key such as dataset, type or document."""
    groups: dict[str, list[QuestionResult]] = {}
    for result in results:
        groups.setdefault(key(result), []).append(result)
    return {name: summarize(group) for name, group in sorted(groups.items())}
