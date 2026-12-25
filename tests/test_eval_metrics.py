import pytest

from eval.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    ROW10_MIN_CS,
    QuestionResult,
    citation_summary,
    is_correct_and_supported,
    is_unsupported_answer,
    keep_rule,
    paired_bootstrap,
    percentile,
    recall_at_k,
    reciprocal_rank,
    row10_rules,
    row_scores,
    summarize,
    summarize_by,
    top_k_chunks,
)
from src.common.types import Citation, RetrievedChunk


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


# --- the paired bootstrap and the keep rule (eval/notes/retrieval.md, "The keep rule") ------------


def test_the_bootstrap_settings_are_the_ones_written_in_the_ablation_notes() -> None:
    assert BOOTSTRAP_RESAMPLES == 10_000
    assert BOOTSTRAP_SEED == 20261201


def test_percentile_interpolates_between_sorted_values() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([4.0, 1.0, 3.0, 2.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    assert percentile([0.0, 10.0], 2.5) == pytest.approx(0.25)


def test_the_same_gain_on_every_question_gives_a_zero_width_interval() -> None:
    old = {f"q{i}": 0.5 for i in range(10)}
    new = {f"q{i}": 0.75 for i in range(10)}
    boot = paired_bootstrap(old, new)
    assert boot.n == 10
    assert (boot.mean_difference, boot.low, boot.high) == (0.25, 0.25, 0.25)


def test_a_known_answer_on_two_questions() -> None:
    # Differences 0 and 1. A resample of two has a mean of 0 (1 in 4), 0.5 (2 in 4) or 1
    # (1 in 4), so the 2.5th percentile is 0 and the 97.5th is 1, and the interval touches 0.
    boot = paired_bootstrap({"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 1.0})
    assert boot.mean_difference == 0.5
    assert (boot.low, boot.high) == (0.0, 1.0)


def test_the_bootstrap_pairs_questions_by_id_not_by_order() -> None:
    old = {"a": 0.0, "b": 1.0}
    new = {"b": 1.0, "a": 0.0}  # same scores, listed the other way round
    boot = paired_bootstrap(old, new)
    assert (boot.mean_difference, boot.low, boot.high) == (0.0, 0.0, 0.0)


def test_the_bootstrap_is_repeatable_with_its_seed() -> None:
    old = {f"q{i}": float(i % 3 == 0) for i in range(30)}
    new = {f"q{i}": float(i % 2 == 0) for i in range(30)}
    first, second = paired_bootstrap(old, new), paired_bootstrap(old, new)
    assert first == second
    assert first.low < first.mean_difference < first.high


def test_the_bootstrap_refuses_unpaired_or_empty_sets() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError):
        paired_bootstrap({}, {})


def arm(recalls: dict[str, float]) -> list[QuestionResult]:
    """One arm of a comparison: questions whose id starts with "g" are golden."""
    return [
        result(id=qid, dataset="golden" if qid.startswith("g") else "financebench", recall=r)
        for qid, r in recalls.items()
    ]


def scores(golden: list[float], finance: list[float]) -> dict[str, float]:
    return {
        **{f"g{i}": r for i, r in enumerate(golden)},
        **{f"f{i}": r for i, r in enumerate(finance)},
    }


def test_a_clear_gain_that_keeps_the_golden_set_is_kept() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([1.0] * 4, [1.0] * 4 + [0.0] * 12))  # 4 of 20 questions gain a page
    decision = keep_rule(old, new)
    assert decision.recall_gain == pytest.approx(0.2)
    assert decision.checks == {
        "recall_gain_at_least_0.030": True,
        "bootstrap_interval_above_0": True,
        "golden_falls_by_at_most_one_question": True,
    }
    assert decision.keep


def test_a_gain_under_three_points_is_not_kept() -> None:
    old = arm(scores([1.0] * 4, [0.5] * 96))
    new = arm(scores([1.0] * 4, [0.5] * 94 + [1.0] * 2))  # +1.0 over 100 questions: 0.010
    decision = keep_rule(old, new)
    assert decision.recall_gain == pytest.approx(0.01)
    assert not decision.checks["recall_gain_at_least_0.030"]
    assert not decision.keep


def test_a_gain_that_rests_on_one_question_is_noise() -> None:
    # One question of 20 gains a page: a mean gain of 0.05, but a resample without that
    # question shows no gain, so the interval starts at 0.
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([1.0] * 4, [1.0] + [0.0] * 15))
    decision = keep_rule(old, new)
    assert decision.recall_gain == pytest.approx(0.05)
    assert decision.checks["recall_gain_at_least_0.030"]
    assert decision.bootstrap.low == 0.0
    assert not decision.checks["bootstrap_interval_above_0"]
    assert not decision.keep


def test_losing_one_golden_question_is_allowed_and_two_is_not() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    one_lost = arm(scores([1.0] * 3 + [0.0], [1.0] * 8 + [0.0] * 8))
    two_lost = arm(scores([1.0] * 2 + [0.0] * 2, [1.0] * 8 + [0.0] * 8))
    assert keep_rule(old, one_lost).golden_questions_lost == 1.0
    assert keep_rule(old, one_lost).keep
    assert keep_rule(old, two_lost).golden_questions_lost == 2.0
    assert not keep_rule(old, two_lost).checks["golden_falls_by_at_most_one_question"]
    assert not keep_rule(old, two_lost).keep


def test_two_half_lost_golden_questions_count_as_one() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([0.5, 0.5, 1.0, 1.0], [1.0] * 8 + [0.0] * 8))
    assert keep_rule(old, new).golden_questions_lost == 1.0
    assert keep_rule(old, new).checks["golden_falls_by_at_most_one_question"]


def test_unanswerable_questions_are_left_out_of_the_comparison() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([1.0] * 4, [1.0] * 4 + [0.0] * 12))
    unanswerable = result(id="g-u", is_unanswerable=True, recall=None, reciprocal_rank=None)
    decision = keep_rule([*old, unanswerable], [*new, unanswerable])
    assert decision.bootstrap.n == 20


def test_the_reranker_must_also_meet_the_latency_and_memory_limits() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([1.0] * 4, [1.0] * 4 + [0.0] * 12))
    fast = keep_rule(old, new, reranker_median_added_seconds=1.0, reranker_peak_memory_gb=2.0)
    slow = keep_rule(old, new, reranker_median_added_seconds=1.2, reranker_peak_memory_gb=1.0)
    heavy = keep_rule(old, new, reranker_median_added_seconds=0.5, reranker_peak_memory_gb=2.5)
    assert fast.keep and fast.checks["reranker_median_added_latency_at_most_1.0_s"]
    assert not slow.keep and not slow.checks["reranker_median_added_latency_at_most_1.0_s"]
    assert not heavy.keep and not heavy.checks["reranker_peak_memory_at_most_2_gb"]
    with pytest.raises(ValueError):
        keep_rule(old, new, reranker_median_added_seconds=0.5)  # both or neither


def test_the_keep_rule_refuses_arms_with_different_questions() -> None:
    old = arm(scores([1.0] * 4, [0.0] * 16))
    new = arm(scores([1.0] * 4, [0.0] * 15))
    with pytest.raises(ValueError):
        keep_rule(old, new)


# --- row 10: answers with citations -----------------------------------------------------------


def cited(valid=True, numbers=0, found=0) -> Citation:
    return Citation(
        claim="c",
        source=1 if valid else 6,
        page=1,
        chunk_id=1 if valid else None,
        valid=valid,
        page_matches=valid,
        numbers=numbers,
        numbers_found=found,
    )


def test_a_parse_failure_counts_as_wrong_and_in_u_and_never_in_cs() -> None:
    failed = result(parse_failed=True, correct=False, faithful=False)
    assert is_unsupported_answer(failed) and not is_correct_and_supported(failed)
    # Even a stray "yes" verdict cannot make a parse failure count as correct and supported.
    assert not is_correct_and_supported(result(parse_failed=True, correct=True, faithful=True))
    assert not is_unsupported_answer(result(abstained=True, faithful=None))


def test_row_scores_count_cs_u_and_refusals() -> None:
    results = [
        result(id="a", correct=True, faithful=True),
        result(id="b", correct=True, faithful=False),
        result(id="c", parse_failed=True, correct=False, faithful=False),
        result(id="d", abstained=True, correct=False),
        result(id="e", dataset="financebench", correct=True, faithful=True),
        result(id="u", type="unanswerable", is_unanswerable=True, abstained=True, recall=None),
    ]
    scores = row_scores(results)
    assert (scores["answerable"], scores["cs"], scores["u"], scores["i_dont_know"]) == (5, 2, 2, 1)
    assert (scores["golden_correct"], scores["golden_answerable"]) == (2, 4)
    assert (scores["unanswerable_refused"], scores["parse_failures"]) == (1, 1)


def test_citation_summary_counts_valid_citations_and_leaves_out_idk_and_failures() -> None:
    results = [
        result(id="a", citations=[cited(), cited(valid=False)]),
        result(id="b", citations=[cited(numbers=2, found=1)]),
        result(id="c", citations=[]),  # an answer with no citation
        result(id="d", abstained=True, citations=[cited(valid=False)]),  # not counted
        result(id="e", parse_failed=True),
    ]
    summary = citation_summary(results)
    assert (summary["citations"], summary["valid"], summary["valid_share"]) == (3, 2, 0.6667)
    assert (summary["answers_given"], summary["answers_without_citation"]) == (3, 1)
    assert (summary["numbers"], summary["numbers_found_in_cited_passage"]) == (2, 1)


def row10_set(*, cs=81, golden_correct=37, refused=8, failures=0, valid=100, invalid=0):
    """189 answerable (39 golden) and 8 unanswerable questions, built to the given counts.

    The correct-and-supported answers are FinanceBench ones, so golden "correct" is set apart.
    """
    results = []
    for i in range(189):
        golden = i < 39
        in_cs = 39 <= i < 39 + cs
        if valid > i:
            citations = [cited()]
        elif valid + invalid > i:
            citations = [cited(valid=False)]
        else:
            citations = []
        results.append(
            result(
                id=f"q{i}",
                dataset="golden" if golden else "financebench",
                correct=(i < golden_correct) if golden else in_cs,
                faithful=in_cs,
                parse_failed=i >= 189 - failures,
                citations=citations,
            )
        )
    for i in range(8):
        results.append(
            result(
                id=f"u{i}",
                type="unanswerable",
                is_unanswerable=True,
                recall=None,
                abstained=i < refused,
            )
        )
    return results


BASELINE = {f"q{i}": 39 <= i < 120 for i in range(189)}


def test_row10_keeps_a_row_that_meets_every_line() -> None:
    rule = row10_rules(row10_set(), BASELINE)
    assert rule["kept"] and all(rule["checks"].values())
    assert rule["scores"]["cs"] == 81 and rule["cs_change"]["mean"] == 0


@pytest.mark.parametrize(
    ("changes", "failing"),
    [
        ({"cs": ROW10_MIN_CS - 1}, "cs"),
        ({"golden_correct": 35}, "golden_correct"),
        ({"refused": 6}, "unanswerable_refused"),
        ({"failures": 3}, "parse_failures"),
        ({"valid": 94, "invalid": 6}, "valid_citations"),
        ({"valid": 0}, "valid_citations"),  # no citation at all fails rule 5
    ],
)
def test_row10_fails_just_past_each_line(changes, failing) -> None:
    rule = row10_rules(row10_set(**changes), BASELINE)
    assert not rule["kept"] and [k for k, ok in rule["checks"].items() if not ok] == [failing]


def test_row10_holds_exactly_on_each_line() -> None:
    rule = row10_rules(
        row10_set(cs=78, golden_correct=36, refused=7, failures=2, valid=95, invalid=5), BASELINE
    )
    assert rule["checks"]["golden_correct"] and rule["checks"]["unanswerable_refused"]
    assert rule["checks"]["parse_failures"] and rule["checks"]["valid_citations"]
    assert rule["scores"]["cs"] == 78


def test_the_number_check_decides_nothing() -> None:
    """Report-only: claims whose numbers are not in the cited passage never change the rule."""
    plain = row10_rules(row10_set(), BASELINE)
    results = row10_set()
    for r in results:
        r.citations = [c.model_copy(update={"numbers": 3, "numbers_found": 0}) for c in r.citations]
    numbers_missing = row10_rules(results, BASELINE)
    assert numbers_missing["checks"] == plain["checks"] and numbers_missing["kept"]
    assert set(plain["checks"]) == {
        "cs",
        "golden_correct",
        "unanswerable_refused",
        "parse_failures",
        "valid_citations",
    }


# --- row 12, part one: the ceiling --------------------------------------------------------------


def test_the_ceiling_counts_only_the_complex_questions_room_to_rise() -> None:
    from eval.metrics import row12_ceiling

    recall = {"a": 0.0, "b": 0.5, "c": 1.0, "d": 0.25}
    assert row12_ceiling(recall, {"a", "b", "c"}) == pytest.approx((1.0 + 0.5 + 0.0) / 4)
    assert row12_ceiling(recall, set()) == 0.0
    assert row12_ceiling(recall, {"d", "not-answerable"}) == pytest.approx(0.75 / 4)
    with pytest.raises(ValueError):
        row12_ceiling({}, {"a"})


@pytest.mark.parametrize(
    ("ceiling", "stops"),
    [(0.0, True), (0.0299, True), (0.029999999, True), (0.030, False), (0.0301, False)],
)
def test_the_ceiling_stop_rule_ends_row_12_below_0_030(ceiling, stops) -> None:
    from eval.metrics import ROW12_CEILING_MIN, row12_ceiling_stops

    assert ROW12_CEILING_MIN == 0.030
    assert row12_ceiling_stops(ceiling) is stops


# --- row 12 control: the keep rule ----------------------------------------------------------------


def control_case(
    *, cs=85, correct=91, golden_correct=39, refused=8, parse_failures=0, valid=100, cs_ids=None
):
    """189 answerable results paired with row 10 (79 CS, 91 correct), and 8 unanswerable ones.

    The first 39 answerable questions are golden. Answers are correct for the first ``correct``
    (golden ones beyond ``golden_correct`` are made wrong) and supported for the first ``cs`` of
    those, unless ``cs_ids`` names them. One answer carries 100 citations, ``valid`` of them valid.
    """
    from src.common.types import Citation

    ids = [f"q{i:03d}" for i in range(189)]
    baseline = {q: (i < 79, i < 91) for i, q in enumerate(ids)}
    supported = set(cs_ids) if cs_ids is not None else set(ids[:cs])
    results = []
    for i, q in enumerate(ids):
        golden = i < 39
        is_correct = i < correct and not (golden and i >= golden_correct)
        results.append(
            result(
                id=q,
                dataset="golden" if golden else "financebench",
                correct=is_correct,
                faithful=q in supported,
                judged=True,
            )
        )
    results[-1] = results[-1].model_copy(
        update={
            "citations": [
                Citation(claim="c", source=1, page=1, valid=n < valid) for n in range(100)
            ]
        }
    )
    for j in range(8):
        results.append(result(id=f"u{j}", is_unanswerable=True, recall=None, abstained=j < refused))
    for j in range(parse_failures):
        results[j] = results[j].model_copy(update={"parse_failed": True})
    return results, baseline


def control_checks(results, baseline, cost=0.009, latency=3.5):
    from eval.metrics import row12_control_rules

    return row12_control_rules(results, baseline, mean_cost_usd=cost, mean_latency_s=latency)


def test_the_control_rule_holds_when_every_line_holds() -> None:
    rule = control_checks(*control_case())
    assert rule["kept"] and set(rule["checks"]) == {
        "cs",
        "golden_correct",
        "unanswerable_refused",
        "parse_failures",
        "valid_citations",
        "cost_and_latency",
        "correct",
    }
    assert rule["correct_change"]["mean"] == pytest.approx(0.0)


@pytest.mark.parametrize(("cs", "holds"), [(85, True), (84, False)])
def test_control_cs_needs_6_more_than_row_10(cs, holds) -> None:
    assert control_checks(*control_case(cs=cs))["checks"]["cs"] is holds


def test_control_cs_fails_when_the_interval_reaches_0_even_at_85() -> None:
    # 85 CS answers, but 26 gained and 20 lost against row 10: the interval is not above 0.
    ids = [f"q{i:03d}" for i in range(20, 105)]
    rule = control_checks(*control_case(cs_ids=ids, correct=105))
    assert rule["scores"]["cs"] == 85
    assert rule["cs_change"]["low"] <= 0 and rule["checks"]["cs"] is False


@pytest.mark.parametrize(("golden", "holds"), [(36, True), (35, False)])
def test_control_golden_correct_at_least_36(golden, holds) -> None:
    assert control_checks(*control_case(golden_correct=golden))["checks"]["golden_correct"] is holds


@pytest.mark.parametrize(("refused", "holds"), [(7, True), (6, False)])
def test_control_refuses_at_least_7_of_8(refused, holds) -> None:
    rule = control_checks(*control_case(refused=refused))
    assert rule["checks"]["unanswerable_refused"] is holds


@pytest.mark.parametrize(("failures", "holds"), [(2, True), (3, False)])
def test_control_allows_at_most_2_parse_failures(failures, holds) -> None:
    rule = control_checks(*control_case(parse_failures=failures))
    assert rule["checks"]["parse_failures"] is holds


@pytest.mark.parametrize(("valid", "holds"), [(95, True), (94, False)])
def test_control_needs_95_percent_valid_citations(valid, holds) -> None:
    assert control_checks(*control_case(valid=valid))["checks"]["valid_citations"] is holds


@pytest.mark.parametrize(
    ("cost", "latency", "holds"),
    [
        (0.012, 6.0, True),
        (0.0121, 3.0, False),
        (0.009, 6.01, False),
        (None, 3.0, False),
        (0.009, None, False),
    ],
)
def test_control_cost_and_latency_limits(cost, latency, holds) -> None:
    checks = control_checks(*control_case(), cost=cost, latency=latency)["checks"]
    assert checks["cost_and_latency"] is holds


@pytest.mark.parametrize(("correct", "holds"), [(91, True), (90, False)])
def test_control_correct_stays_at_least_row_10s_91(correct, holds) -> None:
    rule = control_checks(*control_case(cs=79, correct=correct))
    assert rule["checks"]["correct"] is holds


def test_a_parse_failure_is_never_counted_correct_by_the_control() -> None:
    results, baseline = control_case(correct=92)
    results[50] = results[50].model_copy(update={"parse_failed": True})  # one of the 92
    assert control_checks(results, baseline)["checks"]["correct"] is True  # 91 left
    results[51] = results[51].model_copy(update={"parse_failed": True})
    assert control_checks(results, baseline)["checks"]["correct"] is False


@pytest.mark.parametrize(
    ("scores", "broken"),
    [
        ({"golden_correct": 36, "unanswerable_refused": 7, "parse_failures": 2}, []),
        (
            {"golden_correct": 35, "unanswerable_refused": 7, "parse_failures": 2},
            ["golden_correct"],
        ),
        (
            {"golden_correct": 39, "unanswerable_refused": 6, "parse_failures": 0},
            ["unanswerable_refused"],
        ),
        (
            {"golden_correct": 39, "unanswerable_refused": 8, "parse_failures": 3},
            ["parse_failures"],
        ),
    ],
)
def test_the_control_pilot_stops_when_it_already_breaks_a_rule(scores, broken) -> None:
    from eval.metrics import row12_control_pilot_breaks

    assert row12_control_pilot_breaks(scores) == broken


def test_answers_citing_ranks_6_to_10() -> None:
    from eval.metrics import answers_citing_ranks
    from src.common.types import Citation

    def cited(qid, *sources, **changes):
        return result(
            id=qid,
            citations=[Citation(claim="c", source=s, page=1, valid=s <= 10) for s in sources],
            **changes,
        )

    results = [
        cited("a", 1, 6),  # counts
        cited("b", 10),  # counts
        cited("c", 5),
        cited("d", 11),  # not shown: an invalid citation does not count
        cited("e", 7, abstained=True),  # "I don't know" is not an answer given
        cited("f"),
    ]
    assert answers_citing_ranks(results) == {"answers_given": 5, "citing": 2, "share": 0.4}
