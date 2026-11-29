"""Stand-in pipelines used to test the harness itself.

  stub           abstains on everything
  oracle         returns the gold answer (a correct harness and judge must accept all of them)
  wrong-numbers  returns the gold answer with every number changed (the judge must reject them)
  wrong-swap     returns the gold answer of a different question (the judge must reject them)

All three gold-based pipelines retrieve the correct pages, so only the answer text differs.
"""

import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal

from eval.datasets import EvalQuestion
from src.common.types import Answer, RetrievedChunk

ABSTAIN_TEXT = "I could not find enough evidence in the documents to answer this."

# A number: digits with optional thousands commas and optional decimals (5.2, 1,577, 2,160.49).
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
# Each number is multiplied by this, so the result is clearly a different value, not a rounding.
FACTOR = Decimal("1.37")


def _change_number(token: str) -> str:
    """Change one number to a clearly different one, keeping its decimals and commas."""
    plain = token.replace(",", "")
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    unit = Decimal(1).scaleb(-decimals)  # the smallest step shown, e.g. 0.01 for two decimals
    value = Decimal(plain)
    new = (value * FACTOR).quantize(unit, rounding=ROUND_HALF_UP)
    if new == value:  # tiny or zero values can round back to themselves
        new = value + 3 * unit
    return f"{new:,.{decimals}f}" if "," in token else f"{new:.{decimals}f}"


def change_numbers(text: str) -> str:
    """Return the text with every number changed. Text without numbers is returned unchanged."""
    return NUMBER.sub(lambda match: _change_number(match.group(0)), text)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def pick_other_answer(question: EvalQuestion, pool: list[EvalQuestion]) -> str | None:
    """The gold answer of another question: same dataset, different document, different text.

    The choice is deterministic (a hash of the two ids), so every run picks the same one.
    """
    own = _normalize(question.expected_answer or "")
    candidates = [
        other
        for other in pool
        if other.dataset == question.dataset
        and other.document != question.document
        and _normalize(other.expected_answer or "") != own
    ]
    if not candidates:
        return None
    chosen = min(
        candidates,
        key=lambda other: hashlib.sha256(f"{question.id}|{other.id}".encode()).hexdigest(),
    )
    return chosen.expected_answer


class StubPipeline:
    """Abstains on every question. Costs nothing and needs no documents."""

    name = "stub"

    def answer(self, question: str) -> Answer:
        return Answer(text=ABSTAIN_TEXT, abstained=True, chunks=[])


class _GoldPipeline:
    """Base for pipelines that look up the gold data for each question and retrieve its pages."""

    name = "gold"

    def __init__(self, questions: list[EvalQuestion]) -> None:
        self._by_text: dict[str, EvalQuestion] = {}
        for q in questions:
            existing = self._by_text.get(q.question)
            if existing is not None and (
                existing.expected_answer != q.expected_answer or existing.pages != q.pages
            ):
                raise ValueError(f"two different questions share the same text: {q.id}")
            self._by_text[q.question] = q
        self._pool = [q for q in questions if not q.is_unanswerable]

    def answer(self, question: str) -> Answer:
        q = self._by_text.get(question)
        if q is None or q.is_unanswerable or q.expected_answer is None:
            return Answer(text=ABSTAIN_TEXT, abstained=True, chunks=[])
        chunks = [
            RetrievedChunk(document=q.document, pages=[page], rank=i)
            for i, page in enumerate(q.pages, start=1)
        ]
        text = self._answer_text(q)
        if text is None:  # nothing suitable to say: abstain, still with the right pages
            return Answer(text=ABSTAIN_TEXT, abstained=True, chunks=chunks)
        return Answer(text=text, abstained=False, chunks=chunks)

    def _answer_text(self, q: EvalQuestion) -> str | None:
        raise NotImplementedError


class OraclePipeline(_GoldPipeline):
    """Cheats by reading the gold answers. A correct harness must give it perfect scores."""

    name = "oracle"

    def _answer_text(self, q: EvalQuestion) -> str | None:
        return q.expected_answer


class WrongNumbersPipeline(_GoldPipeline):
    """The gold answer with every number changed.

    Answers that contain no numbers cannot be corrupted this way, so the pipeline abstains on
    them (they are not shown to the judge).
    """

    name = "wrong-numbers"

    def _answer_text(self, q: EvalQuestion) -> str | None:
        gold = q.expected_answer or ""
        changed = change_numbers(gold)
        return changed if changed != gold else None


class WrongSwapPipeline(_GoldPipeline):
    """The gold answer that belongs to a different question, from a different document."""

    name = "wrong-swap"

    def _answer_text(self, q: EvalQuestion) -> str | None:
        return pick_other_answer(q, self._pool)
