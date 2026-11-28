"""Stand-in pipelines used to test the harness itself."""

from eval.datasets import EvalQuestion
from src.common.types import Answer, RetrievedChunk

ABSTAIN_TEXT = "I could not find enough evidence in the documents to answer this."


class StubPipeline:
    """Abstains on every question. Costs nothing and needs no documents."""

    name = "stub"

    def answer(self, question: str) -> Answer:
        return Answer(text=ABSTAIN_TEXT, abstained=True, chunks=[])


class OraclePipeline:
    """Cheats by reading the gold answers. A correct harness must give it perfect scores."""

    name = "oracle"

    def __init__(self, questions: list[EvalQuestion]) -> None:
        self._by_text: dict[str, EvalQuestion] = {}
        for q in questions:
            existing = self._by_text.get(q.question)
            if existing is not None and (
                existing.expected_answer != q.expected_answer or existing.pages != q.pages
            ):
                raise ValueError(f"two different questions share the same text: {q.id}")
            self._by_text[q.question] = q

    def answer(self, question: str) -> Answer:
        q = self._by_text.get(question)
        if q is None or q.is_unanswerable or q.expected_answer is None:
            return Answer(text=ABSTAIN_TEXT, abstained=True, chunks=[])
        chunks = [
            RetrievedChunk(document=q.document, pages=[page], rank=i)
            for i, page in enumerate(q.pages, start=1)
        ]
        return Answer(text=q.expected_answer, abstained=False, chunks=chunks)
