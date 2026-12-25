"""Row 12, part one: the router's rules, as the notes fix them."""

import re
from pathlib import Path

import pytest

from eval.experiments import route as router
from eval.experiments.route import COMPLEX, ROUTER_WORDS, SIMPLE, matched_rules, route

NOTES = Path(__file__).resolve().parents[1] / "eval" / "notes" / "answers.md"


def notes_section() -> str:
    text = NOTES.read_text(encoding="utf-8")
    start = text.index("### Row 12: settings fixed before any call, part one")
    return text[start : text.index("\n### ", start + 10)]


# --- the rules equal the notes ------------------------------------------------------------------


def test_the_word_list_is_the_notes_list_byte_for_byte():
    section = notes_section()
    start = section.index("(a hyphenated word counts as one word):")
    block = section[start : section.index("4. **Length:**", start)]
    assert tuple(re.findall(r"`([^`]+)`", block)) == ROUTER_WORDS
    assert len(set(ROUTER_WORDS)) == len(ROUTER_WORDS) == 34


def test_the_thresholds_are_the_notes_thresholds():
    section = notes_section()
    assert router.MIN_QUESTION_MARKS == 2
    assert "the question contains two or more `?` characters." in section
    assert router.MIN_DIFFERENT_YEARS == 2
    assert "two or more different four-digit years from 1900 to 2099" in section
    assert router.MAX_SIMPLE_WORDS == 40
    assert "the question has more than 40 words" in section


# --- the word rule -------------------------------------------------------------------------------


@pytest.mark.parametrize("word", ROUTER_WORDS)
def test_every_listed_word_makes_a_question_complex(word):
    assert route(f"What is the {word} here") == COMPLEX


@pytest.mark.parametrize(
    "question",
    [
        "How did revenue CHANGE",  # any case
        "Revenue Growth in the year",
        "What is the debt-to-equity Ratio?",  # the ratio is its own word here
        "Sales vs. costs",  # punctuation ends a word
        "(Compare) the two",
        "What was the YoY figure",
    ],
)
def test_words_match_whole_and_regardless_of_case(question):
    assert matched_rules(question) == ["words"]


@pytest.mark.parametrize(
    "question",
    [
        "What changes-adjusted figure was reported",  # a hyphenated word is one word
        "What was the ratio-based score",
        "How much is exchanged",  # "change" inside a longer word
        "What is the increaseable amount",
        "What does the eachway bet pay",
        "Which betweenness score",
        "What are the growths",  # not on the list
        "What are the dividends",
        "What is net revenue",
    ],
)
def test_parts_of_words_and_hyphenated_words_do_not_match(question):
    assert matched_rules(question) == []
    assert route(question) == SIMPLE


def test_year_over_year_counts_as_one_listed_word():
    assert matched_rules("What was the year-over-year figure") == ["words"]
    assert matched_rules("What was the year over year figure") == []


# --- the year rule -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "years"),
    [
        ("What was it in FY2019 and FY2021", True),  # inside FY2019
        ("Revenue in 2019 and 2021", True),
        ("Revenue in 1999 and 2000", True),
        ("Revenue in 2019 and in 2019 again", False),  # the same year twice
        ("Revenue in 2019", False),
        ("Revenue of 120195 and 2019", False),  # 120195 holds no year
        ("Revenue of 20195 and 2019", False),
        ("Revenue in 1899 and 2100", False),  # outside 1900 to 2099
        ("Revenue in 2019/2020", True),
        ("Revenue in 2019-20", False),  # "20" is not a four-digit year
    ],
)
def test_the_year_rule(question, years):
    assert ("years" in matched_rules(question)) is years


# --- the question-mark and length rules -----------------------------------------------------------


def test_two_question_marks_make_a_question_complex():
    assert matched_rules("What was revenue?") == []
    assert matched_rules("What was revenue? What was profit?") == ["question_marks"]
    assert matched_rules("What was revenue??") == ["question_marks"]


def test_40_words_are_simple_and_41_complex():
    assert route(" ".join(["word"] * 40)) == SIMPLE
    assert matched_rules(" ".join(["word"] * 41)) == ["length"]
    assert route("word\n" * 41) == COMPLEX  # line breaks separate words too
    assert route(("word " * 40).strip() + "  ") == SIMPLE  # extra spaces are not words


def test_all_rules_can_match_at_once():
    question = "Compare 2019 and 2020? And why? " + " ".join(["word"] * 40)
    assert matched_rules(question) == ["question_marks", "years", "words", "length"]
