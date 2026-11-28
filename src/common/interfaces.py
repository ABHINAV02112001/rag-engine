"""Small interfaces so each swappable piece can be replaced behind a stable contract."""

from typing import Protocol

from src.common.types import Answer


class Pipeline(Protocol):
    """Anything that can answer a question. The eval harness only needs this."""

    name: str

    def answer(self, question: str) -> Answer: ...
