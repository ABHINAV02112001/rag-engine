"""Retrieval, abstention and correctness metrics, grouping of results, and the keep rule."""

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.common.types import Citation, RetrievedChunk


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
    # Cited answers only (row 10 onward): the claims and what they cite, and whether the reply
    # could not be read. A parse failure counts as wrong and as unsupported, never left out.
    citations: list[Citation] = []
    parse_failed: bool = False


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


# --- comparing two arms: the paired bootstrap and the keep rule ------------------------------
#
# Written to match eval/notes/retrieval.md, "The keep rule", committed before any run of rows 5
# onward.

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261201
MIN_RECALL_GAIN = 0.030
MAX_GOLDEN_QUESTIONS_LOST = 1.0
RERANKER_MAX_MEDIAN_ADDED_SECONDS = 1.0
RERANKER_MAX_PEAK_MEMORY_GB = 2.0  # decimal: 1 GB = 1,000 MB, so the limit is 2,000 MB
_TOLERANCE = 1e-9  # so that a gain of exactly 0.030 is not lost to floating-point rounding


def percentile(values: list[float], pct: float) -> float:
    """The pct-th percentile, interpolating linearly between the sorted values (as numpy does)."""
    if not values:
        raise ValueError("percentile of nothing")
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


@dataclass(frozen=True)
class PairedBootstrap:
    n: int  # questions compared
    mean_difference: float  # mean of (new - old) over the questions
    low: float  # 2.5th percentile of the resampled mean differences
    high: float  # 97.5th percentile


def paired_bootstrap(
    old: Mapping[str, float],
    new: Mapping[str, float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> PairedBootstrap:
    """A 95% interval for the mean per-question difference new - old, paired by question id.

    Each resample draws len(questions) questions with replacement and takes the mean of their
    differences. The same seed always gives the same interval.
    """
    if set(old) != set(new):
        raise ValueError("both arms must score exactly the same questions")
    if not old:
        raise ValueError("nothing to compare")
    ids = sorted(old)  # a fixed order, so the result does not depend on how the dicts were built
    differences = [new[i] - old[i] for i in ids]
    n = len(differences)
    rng = random.Random(seed)
    means = [sum(rng.choices(differences, k=n)) / n for _ in range(resamples)]
    return PairedBootstrap(
        n=n,
        mean_difference=sum(differences) / n,
        low=percentile(means, 2.5),
        high=percentile(means, 97.5),
    )


@dataclass(frozen=True)
class KeepDecision:
    recall_gain: float  # mean recall@k of the new arm minus the old, over the answerable questions
    bootstrap: PairedBootstrap
    golden_questions_lost: float  # golden recall summed over its questions: old minus new
    checks: dict[str, bool]
    keep: bool


def _answerable_recall(results: list[QuestionResult]) -> dict[str, float]:
    scored: dict[str, float] = {}
    for r in results:
        if r.is_unanswerable:
            continue
        if r.recall is None:
            raise ValueError("every answerable question needs a recall score")
        scored[r.id] = r.recall
    return scored


def keep_rule(
    old: list[QuestionResult],
    new: list[QuestionResult],
    *,
    reranker_median_added_seconds: float | None = None,
    reranker_peak_memory_gb: float | None = None,
) -> KeepDecision:
    """Apply the keep rule of eval/notes/retrieval.md to two arms scored on the same questions.

    1. recall@k rises by at least 0.030 over the answerable questions;
    2. the paired bootstrap's 95% interval for that gain lies entirely above 0;
    3. golden recall falls by at most one question's worth (the per-question recalls of the
       golden set, summed, fall by at most 1.0);
    4. for the reranker only (give both numbers): median added latency at most 1.0 s and peak
       memory at most 2 GB (decimal: 2,000 MB, so ``reranker_peak_memory_gb`` is bytes / 1e9).
    """
    if (reranker_median_added_seconds is None) != (reranker_peak_memory_gb is None):
        raise ValueError("give both reranker numbers, or neither")
    old_recall, new_recall = _answerable_recall(old), _answerable_recall(new)
    boot = paired_bootstrap(old_recall, new_recall)
    golden = {r.id for r in old if r.dataset == "golden" and not r.is_unanswerable}
    lost = sum(old_recall[i] for i in golden) - sum(new_recall[i] for i in golden)
    checks = {
        "recall_gain_at_least_0.030": boot.mean_difference >= MIN_RECALL_GAIN - _TOLERANCE,
        "bootstrap_interval_above_0": boot.low > 0,
        "golden_falls_by_at_most_one_question": lost <= MAX_GOLDEN_QUESTIONS_LOST + _TOLERANCE,
    }
    if reranker_median_added_seconds is not None and reranker_peak_memory_gb is not None:
        checks["reranker_median_added_latency_at_most_1.0_s"] = (
            reranker_median_added_seconds <= RERANKER_MAX_MEDIAN_ADDED_SECONDS
        )
        checks["reranker_peak_memory_at_most_2_gb"] = (
            reranker_peak_memory_gb <= RERANKER_MAX_PEAK_MEMORY_GB
        )
    return KeepDecision(
        recall_gain=boot.mean_difference,
        bootstrap=boot,
        golden_questions_lost=round(lost, 9),
        checks=checks,
        keep=all(checks.values()),
    )


# --- row 10: answers with citations --------------------------------------------------------
# Written to match eval/notes/answers.md, "Row 10: settings fixed before any call", committed before
# any paid call of row 10. The number check is reported and is deliberately not a rule.

ROW10_MIN_CS = 78  # of 189: a fall of at most 0.020 from row 1's 81 (77 would be 0.021)
ROW10_MIN_CS_INTERVAL_LOW = -0.050
ROW10_MIN_GOLDEN_CORRECT = 36  # of 39 (row 1: 37)
ROW10_MIN_REFUSED = 7  # of the 8 unanswerable questions
ROW10_MAX_PARSE_FAILURES = 2  # of 197
ROW10_MIN_VALID_CITATIONS = 0.95


def is_unsupported_answer(r: QuestionResult) -> bool:
    """U: an answer was given (not "I don't know") and is unsupported. A parse failure counts."""
    return not r.abstained and (r.parse_failed or r.faithful is False)


def is_correct_and_supported(r: QuestionResult) -> bool:
    """CS: the judge says correct and every claim supported. A parse failure never counts."""
    return not r.parse_failed and r.correct is True and r.faithful is True


def row_scores(results: list[QuestionResult]) -> dict[str, Any]:
    """Counts the rules of rows 10 onward are written in."""
    answerable = [r for r in results if not r.is_unanswerable]
    unanswerable = [r for r in results if r.is_unanswerable]
    golden = [r for r in answerable if r.dataset == "golden"]
    n = len(answerable)
    cs = sum(is_correct_and_supported(r) for r in answerable)
    u = sum(is_unsupported_answer(r) for r in answerable)
    return {
        "answerable": n,
        "correct": sum(r.correct is True for r in answerable),
        "cs": cs,
        "cs_rate": round(cs / n, 4) if n else None,
        "u": u,
        "u_rate": round(u / n, 4) if n else None,
        "i_dont_know": sum(r.abstained for r in answerable),
        "golden_answerable": len(golden),
        "golden_correct": sum(r.correct is True for r in golden),
        "unanswerable": len(unanswerable),
        "unanswerable_refused": sum(r.abstained for r in unanswerable),
        "parse_failures": sum(r.parse_failed for r in results),
        "errors": sum(r.error is not None for r in results),
    }


def citation_summary(results: list[QuestionResult]) -> dict[str, Any]:
    """How the claims of the answers given cite the passages shown.

    "I don't know" answers and parse failures have no counted claims. The page and number counts
    are reported only.
    """
    answered = [r for r in results if not r.abstained and not r.parse_failed]
    citations = [c for r in answered for c in r.citations]
    valid = [c for c in citations if c.valid]
    with_numbers = [c for c in valid if c.numbers]
    return {
        "answers_given": len(answered),
        "answers_without_citation": sum(not r.citations for r in answered),
        "citations": len(citations),
        "valid": len(valid),
        "valid_share": round(len(valid) / len(citations), 4) if citations else None,
        "page_matches": sum(c.page_matches for c in valid),
        "claims_with_numbers": len(with_numbers),
        "numbers": sum(c.numbers for c in with_numbers),
        "numbers_found_in_cited_passage": sum(c.numbers_found for c in with_numbers),
    }


def row10_rules(results: list[QuestionResult], baseline_cs: Mapping[str, bool]) -> dict[str, Any]:
    """The keep rule of row 10, against row 1 judged with v2/f2 (``baseline_cs``: question id ->
    correct and supported, for the 189 answerable questions)."""
    scores = row_scores(results)
    citing = citation_summary(results)
    new_cs = {r.id: float(is_correct_and_supported(r)) for r in results if not r.is_unanswerable}
    bootstrap = paired_bootstrap({i: float(v) for i, v in baseline_cs.items()}, new_cs)
    share = citing["valid_share"]
    checks = {
        "cs": scores["cs"] >= ROW10_MIN_CS and bootstrap.low > ROW10_MIN_CS_INTERVAL_LOW,
        "golden_correct": scores["golden_correct"] >= ROW10_MIN_GOLDEN_CORRECT,
        "unanswerable_refused": scores["unanswerable_refused"] >= ROW10_MIN_REFUSED,
        "parse_failures": scores["parse_failures"] <= ROW10_MAX_PARSE_FAILURES,
        "valid_citations": share is not None and share >= ROW10_MIN_VALID_CITATIONS - _TOLERANCE,
    }
    return {
        "scores": scores,
        "citations": citing,
        "cs_change": {
            "mean": round(bootstrap.mean_difference, 6),
            "low": round(bootstrap.low, 6),
            "high": round(bootstrap.high, 6),
        },
        "checks": checks,
        "kept": all(checks.values()),
    }


# --- row 12, part one: the ceiling of the rewrite step ------------------------------------------

ROW12_CEILING_MIN = 0.030  # below this (compared unrounded), gate A cannot pass: row 12 ends


def row12_ceiling(row10_recall: Mapping[str, float], complex_ids: set[str]) -> float:
    """The most rewriting could add to recall@5: the complex questions' room to rise.

    ``row10_recall`` holds row 10's recall@5 of every answerable question (189); only the
    questions routed to "complex" are rewritten, so only their recall can change.
    """
    if not row10_recall:
        raise ValueError("the ceiling needs row 10's answerable questions")
    room = math.fsum(1.0 - r for q, r in row10_recall.items() if q in complex_ids)
    return room / len(row10_recall)


def row12_ceiling_stops(ceiling: float) -> bool:
    """True if row 12 must end before any paid call."""
    return ceiling < ROW12_CEILING_MIN


# --- row 12 control: ten passages ----------------------------------------------------------------
#
# The rule is in eval/notes/answers.md, "Row 12 control: ten passages, settings fixed before any
# call". It is paired with row 10 (``baseline``: question id -> (correct and supported, correct),
# for the 189 answerable questions).

ROW12C_MIN_CS = 85  # of 189: row 10's 79 plus 6 (0.030 x 189 = 5.67)
ROW12C_MIN_CS_INTERVAL_LOW = 0.0  # the interval's lower end must be above this
ROW12C_MIN_GOLDEN_CORRECT = 36  # of 39
ROW12C_MIN_REFUSED = 7  # of the 8 unanswerable questions
ROW12C_MAX_PARSE_FAILURES = 2  # of 197
ROW12C_MIN_VALID_CITATIONS = 0.95
ROW12C_MAX_MEAN_COST_USD = 0.012  # per question, the answer only
ROW12C_MAX_MEAN_LATENCY_S = 6.0  # per question, the answer only
ROW12C_MIN_CORRECT = 91  # of 189, row 10's own count: "correct" without the support check


def answers_citing_ranks(
    results: list[QuestionResult], low: int = 6, high: int = 10
) -> dict[str, Any]:
    """How many answers given cite at least one passage ranked ``low`` to ``high``."""
    answered = [r for r in results if not r.abstained and not r.parse_failed]
    n = sum(any(c.valid and low <= c.source <= high for c in r.citations) for r in answered)
    return {
        "answers_given": len(answered),
        "citing": n,
        "share": round(n / len(answered), 4) if answered else None,
    }


def row12_control_pilot_breaks(scores: Mapping[str, Any]) -> list[str]:
    """The rules the golden pilot already breaks, so that the row cannot pass."""
    broken = []
    if scores["golden_correct"] < ROW12C_MIN_GOLDEN_CORRECT:
        broken.append("golden_correct")
    if scores["unanswerable_refused"] < ROW12C_MIN_REFUSED:
        broken.append("unanswerable_refused")
    if scores["parse_failures"] > ROW12C_MAX_PARSE_FAILURES:
        broken.append("parse_failures")
    return broken


def _interval(b: PairedBootstrap) -> dict[str, float]:
    return {
        "mean": round(b.mean_difference, 6),
        "low": round(b.low, 6),
        "high": round(b.high, 6),
    }


def row12_control_rules(
    results: list[QuestionResult],
    baseline: Mapping[str, tuple[bool, bool]],
    *,
    mean_cost_usd: float | None,
    mean_latency_s: float | None,
) -> dict[str, Any]:
    """The seven lines of the control's keep rule, against row 10."""
    scores = row_scores(results)
    citing = citation_summary(results)
    answerable = [r for r in results if not r.is_unanswerable]
    new_cs = {r.id: float(is_correct_and_supported(r)) for r in answerable}
    new_correct = {r.id: float(r.correct is True and not r.parse_failed) for r in answerable}
    cs_change = paired_bootstrap({i: float(v[0]) for i, v in baseline.items()}, new_cs)
    correct_change = paired_bootstrap({i: float(v[1]) for i, v in baseline.items()}, new_correct)
    share = citing["valid_share"]
    checks = {
        "cs": scores["cs"] >= ROW12C_MIN_CS and cs_change.low > ROW12C_MIN_CS_INTERVAL_LOW,
        "golden_correct": scores["golden_correct"] >= ROW12C_MIN_GOLDEN_CORRECT,
        "unanswerable_refused": scores["unanswerable_refused"] >= ROW12C_MIN_REFUSED,
        "parse_failures": scores["parse_failures"] <= ROW12C_MAX_PARSE_FAILURES,
        "valid_citations": share is not None and share >= ROW12C_MIN_VALID_CITATIONS - _TOLERANCE,
        "cost_and_latency": (
            mean_cost_usd is not None
            and mean_latency_s is not None
            and mean_cost_usd <= ROW12C_MAX_MEAN_COST_USD + _TOLERANCE
            and mean_latency_s <= ROW12C_MAX_MEAN_LATENCY_S + _TOLERANCE
        ),
        "correct": sum(new_correct.values()) >= ROW12C_MIN_CORRECT,
    }
    return {
        "scores": scores,
        "citations": citing,
        "cs_change": _interval(cs_change),
        "correct_change": _interval(correct_change),  # reported only
        "mean_cost_usd": mean_cost_usd,
        "mean_latency_s": mean_latency_s,
        "checks": checks,
        "kept": all(checks.values()),
    }
