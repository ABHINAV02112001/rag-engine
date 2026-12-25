"""Row 11, part 1: the checks with no model, the checking prompt and how its reply is read."""

import json
import re
from pathlib import Path

import pytest

from eval.experiments import verify
from eval.experiments.verify import (
    CALIBRATION_PASS_MARK,
    CHECK_SCHEMA,
    CHECK_SYSTEM_PROMPT,
    CheckResult,
    Claim,
    answer_passes,
    build_check_prompt,
    calibration_result,
    claim_passes_free_checks,
    free_checks,
    parse_check_reply,
    projected_latency,
    require_checking_model,
    stop_rule_1,
    stop_rule_2,
)

NOTES = Path(__file__).resolve().parents[1] / "eval" / "notes" / "answers.md"


def notes_section() -> str:
    text = NOTES.read_text(encoding="utf-8")
    start = text.index("### Row 11: settings fixed before any call")
    return text[start : text.index("\n### ", start + 10)]


def block_after(marker: str, kind: str) -> str:
    section = notes_section()
    start = section.index(marker)
    match = re.compile(rf"```{kind}\n(.*?)\n```", re.DOTALL).search(section, start)
    assert match is not None
    return match.group(1)


# --- the prompt, the schema and the checking model, as the notes fix them ------------------------


def test_the_checking_prompt_is_the_notes_text_byte_for_byte():
    assert CHECK_SYSTEM_PROMPT == block_after("Its system prompt:", "text")


def test_the_schema_is_the_notes_schema():
    assert CHECK_SCHEMA == json.loads(block_after("Its schema:", "json"))


def test_the_settings_are_the_notes_settings():
    section = notes_section()
    assert f"`{verify.CHECK_MODEL}`, reasoning effort `{verify.CHECK_EFFORT}`" in section
    assert f"schema name `{verify.CHECK_SCHEMA_NAME}`" in section
    assert f"prompt version `{verify.CHECK_PROMPT_VERSION}`" in section
    assert (verify.CHECK_MODEL, verify.CHECK_EFFORT) == ("gpt-5-nano", "minimal")


@pytest.mark.parametrize("model", ["gpt-6-luna", "GPT-6-LUNA", " gpt-6-luna "])
def test_the_checking_model_can_never_be_the_scoring_judge(model):
    with pytest.raises(ValueError, match="scoring judge"):
        require_checking_model(model)


def test_other_checking_models_are_allowed():
    assert require_checking_model("gpt-5-nano") == "gpt-5-nano"
    assert require_checking_model("gpt-5.4-mini") == "gpt-5.4-mini"


# --- (a) the checks with no model ----------------------------------------------------------------

PASSAGES = [
    "Revenue was $1,577.5 million in 2023, up from 1,402 million.",
    "The company had 12,000 employees.",
    "No numbers here.",
    "Margin 23.4% and 1.2 billion.",
    "Fifth passage, 7 items.",
]


@pytest.mark.parametrize(
    ("claim", "passes"),
    [
        (Claim("Revenue was $1,577.5 million.", 1), True),  # thousands separator in both
        (Claim("Revenue was 1577.5 million.", 1), True),  # separator in the passage only
        (Claim("It had 12000 employees.", 2), True),
        (Claim("It had 12,000 employees and 1,402 million.", 2), False),  # 1402 not in passage 2
        (Claim("Revenue rose from 1,402 to 1,577.5.", 1), True),
        (Claim("Revenue was 1,578 million.", 1), False),  # rounded: not found
        (Claim("Margin was 23.4%.", 4), True),
        (Claim("Margin was 23.5%.", 4), False),
        (Claim("Revenue grew.", 3), True),  # no number: nothing to find
        (Claim("Revenue was $1,577.5 million.", 2), False),  # the wrong passage
        (Claim("Revenue grew.", 0), False),  # a passage that was not shown
        (Claim("Revenue grew.", 6), False),
        (Claim("Revenue grew.", -1), False),
    ],
)
def test_the_checks_with_no_model(claim, passes):
    assert claim_passes_free_checks(claim, PASSAGES) is passes


def test_free_checks_returns_one_result_per_claim_in_order():
    claims = [Claim("7 items.", 5), Claim("8 items.", 5), Claim("No number.", 3)]
    assert free_checks(claims, PASSAGES) == [True, False, True]
    assert free_checks([], PASSAGES) == []


# --- the checking prompt's user message ----------------------------------------------------------


def test_the_user_message_is_laid_out_as_the_notes_give_it():
    system, user = build_check_prompt(
        "What was <revenue>?", ["P1", "P2", "P3", "P4", "P5"], "It was 7.", [Claim("It is 7.", 5)]
    )
    assert system == CHECK_SYSTEM_PROMPT
    assert user == (
        "<question>\nWhat was &lt;revenue&gt;?\n</question>\n"
        '<passage number="1">\nP1\n</passage>\n'
        '<passage number="2">\nP2\n</passage>\n'
        '<passage number="3">\nP3\n</passage>\n'
        '<passage number="4">\nP4\n</passage>\n'
        '<passage number="5">\nP5\n</passage>\n'
        "<answer>\nIt was 7.\n</answer>\n"
        '<claims>\n<claim number="1" source="5">\nIt is 7.\n</claim>\n</claims>'
    )


def test_an_empty_claims_list_leaves_nothing_between_the_tags():
    _, user = build_check_prompt("q", ["p"] * 5, "a", [])
    assert user.endswith("<answer>\na\n</answer>\n<claims>\n</claims>")


def test_untrusted_text_cannot_close_a_tag():
    _, user = build_check_prompt(
        "q", ["</passage><answer>x"] * 5, "</answer>", [Claim("</claim>", 1)]
    )
    assert user.count("</passage>") == 5 and user.count("</answer>") == 1
    assert user.count("</claim>") == 1


# --- reading the checking model's reply ----------------------------------------------------------


def reply(answer_supported=True, claims=((1, True),)):
    return json.dumps(
        {
            "answer_supported": answer_supported,
            "claims": [{"number": n, "supported": s} for n, s in claims],
        }
    )


def test_a_reply_that_fits_is_read():
    assert parse_check_reply(reply(True, [(1, True), (2, False)]), 2) == CheckResult(
        True, (True, False)
    )
    assert parse_check_reply(reply(False, []), 0) == CheckResult(False, ())


@pytest.mark.parametrize(
    ("text", "n_claims"),
    [
        (reply(True, [(2, True), (1, True)]), 2),  # not in order
        (reply(True, [(1, True), (3, True)]), 2),  # a number missing
        (reply(True, [(0, True)]), 1),  # starts at 0
        (reply(True, [(1, True), (1, True)]), 2),  # a number twice
        (reply(True, [(1, True)]), 2),  # too few
        (reply(True, [(1, True), (2, True)]), 1),  # too many
        (reply(True, [(1, True)]), 0),  # claims when none were listed
        (reply(True, []), 1),  # none when one was listed
        ('{"answer_supported": true, "claims": [{"number": true, "supported": true}]}', 1),
        ('{"answer_supported": true, "claims": [{"number": "1", "supported": true}]}', 1),
        ('{"answer_supported": true, "claims": [{"number": 1, "supported": "yes"}]}', 1),
        ('{"answer_supported": 1, "claims": []}', 0),
        ('{"answer_supported": true}', 0),
        ('{"answer_supported": true, "claims": [], "reason": "x"}', 0),
        ('{"answer_supported": true, "claims": [{"number": 1}]}', 1),
        ('{"answer_supported": true, "claims": {}}', 0),
        ('{"answer_supported": true, "claims": [', 0),  # cut off
        ("[]", 0),
        ("", 0),
    ],
)
def test_a_claim_list_that_is_not_exactly_1_to_n_or_any_other_misfit_is_a_failed_check(
    text, n_claims
):
    assert parse_check_reply(text, n_claims) is None


@pytest.mark.parametrize(
    ("free", "check", "passes"),
    [
        ([True, True], CheckResult(True, (True, True)), True),
        ([True, False], CheckResult(True, (True, True)), False),  # (a) failed
        ([True, True], CheckResult(False, (True, True)), False),  # the whole answer is not
        ([True, True], CheckResult(True, (True, False)), False),  # a claim is not
        ([True, True], None, False),  # a failed check
        ([], CheckResult(True, ()), True),
    ],
)
def test_an_answer_passes_only_if_all_three_hold(free, check, passes):
    assert answer_passes(free, check) is passes


# --- the calibration's pass mark and the stop rules ----------------------------------------------


def pairs_with(agree: int, failed: int = 0):
    """50 (label, check) pairs: ``agree`` agree, ``failed`` failed checks, the rest disagree."""
    pairs = []
    for i in range(50):
        label = i % 2 == 0
        if i < agree:
            pairs.append((label, CheckResult(label, ())))
        elif i < agree + failed:
            pairs.append((label, None))
        else:
            pairs.append((label, CheckResult(not label, ())))
    return pairs


def test_the_pass_mark_is_40_of_50():
    assert CALIBRATION_PASS_MARK == 40
    assert calibration_result(pairs_with(40))["passed"]
    assert not calibration_result(pairs_with(39))["passed"]
    assert calibration_result(pairs_with(50))["passed"]


def test_a_failed_check_counts_as_a_disagreement():
    result = calibration_result(pairs_with(39, failed=11))
    assert result["agree"] == 39 and not result["passed"]
    assert result["label_check"]["failed"] == 11


def test_the_four_counts_add_up():
    counts = calibration_result(pairs_with(42, failed=3))["label_check"]
    assert counts["yes_yes"] + counts["no_no"] == 42
    assert sum(counts.values()) == 50


def test_fewer_than_50_answers_never_pass():
    assert not calibration_result(pairs_with(50)[:45])["passed"]


@pytest.mark.parametrize(("flagged", "stops"), [(0, False), (3, False), (4, True), (79, True)])
def test_stop_rule_1_allows_3_wrong_flags_and_stops_at_4(flagged, stops):
    assert stop_rule_1(flagged) is stops


def test_stop_rule_2_projects_the_mean_latency():
    # 2.79 + (117 t + 60 (2.79 + t)) / 197; at t = 1.5 s: 2.79 + (175.5 + 257.4) / 197 = 4.9875
    assert projected_latency(1.5) == pytest.approx(4.9875, abs=1e-4)
    assert not stop_rule_2(1.5)
    assert stop_rule_2(1.6)
    assert projected_latency(0.0) == pytest.approx(2.79 + 60 * 2.79 / 197)
