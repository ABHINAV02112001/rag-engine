"""The judge contract. The harness only depends on this, never on a specific model."""

from typing import Protocol

from pydantic import BaseModel


class JudgeVerdict(BaseModel):
    """The judge's decision about one answer."""

    correct: bool
    # One short sentence. Never contains secrets; may describe the answer.
    reason: str = ""


class Judge(Protocol):
    """Grades a system answer against a reference answer."""

    model: str

    def grade(self, question: str, reference: str, answer: str) -> JudgeVerdict: ...
