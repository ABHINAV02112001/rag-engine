"""The judge contract. The harness only depends on this, never on a specific model."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel


class JudgeVerdict(BaseModel):
    """The judge's decision about one answer.

    ``correct`` means "the answer matches the reference" for a correctness check, and "every
    claim in the answer is supported by the passages" for a faithfulness check.
    """

    correct: bool
    # One short sentence. Never contains secrets; may describe the answer.
    reason: str = ""


class Judge(Protocol):
    """Grades system answers."""

    model: str

    def grade(self, question: str, reference: str, answer: str) -> JudgeVerdict:
        """Is the answer correct, compared with the reference answer?"""
        ...

    def check_faithfulness(self, passages: Sequence[str], answer: str) -> JudgeVerdict:
        """Is every claim in the answer supported by these passages (and nothing else)?"""
        ...
