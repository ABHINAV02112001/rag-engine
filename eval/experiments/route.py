"""Row 12, part one: the router. Rules only, no model.

The rules are written in eval/notes/answers.md, "Row 12: settings fixed before any call, part one",
and were committed before any check. A question is "complex" if any rule matches, else "simple".
The router reads the question text only, never a reference answer or a retrieval result.

Nothing here prints or logs a question.
"""

import re

SIMPLE = "simple"
COMPLEX = "complex"

MIN_QUESTION_MARKS = 2  # two or more "?" characters
MIN_DIFFERENT_YEARS = 2  # two or more different years from 1900 to 2099
MAX_SIMPLE_WORDS = 40  # more than 40 words is complex

ROUTER_WORDS = (
    "compare",
    "compared",
    "compares",
    "comparing",
    "comparison",
    "difference",
    "differences",
    "different",
    "differ",
    "change",
    "changed",
    "changes",
    "increase",
    "increased",
    "increases",
    "decrease",
    "decreased",
    "decreases",
    "growth",
    "grew",
    "grow",
    "grown",
    "ratio",
    "ratios",
    "versus",
    "vs",
    "between",
    "both",
    "each",
    "respectively",
    "trend",
    "trends",
    "year-over-year",
    "yoy",
)
_WORDS = frozenset(ROUTER_WORDS)

# Four digits starting with 19 or 20, with no digit directly before or after (so "FY2019" holds
# a year, "120195" does not).
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
# A word: letters and digits, with hyphens inside it (a hyphenated word counts as one word).
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def years_in(question: str) -> set[str]:
    return set(_YEAR.findall(question))


def words_in(question: str) -> list[str]:
    """The whole words of the question, lower-cased."""
    return [w.casefold() for w in _WORD.findall(question)]


def matched_rules(question: str) -> list[str]:
    """The names of the rules the question matches, in the notes' order."""
    rules = []
    if question.count("?") >= MIN_QUESTION_MARKS:
        rules.append("question_marks")
    if len(years_in(question)) >= MIN_DIFFERENT_YEARS:
        rules.append("years")
    if any(w in _WORDS for w in words_in(question)):
        rules.append("words")
    if len(question.split()) > MAX_SIMPLE_WORDS:
        rules.append("length")
    return rules


def route(question: str) -> str:
    """'complex' if any rule matches, else 'simple'."""
    return COMPLEX if matched_rules(question) else SIMPLE
