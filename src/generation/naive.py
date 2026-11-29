"""The naive Phase 1 pipeline: embed the question, fetch the top 5 chunks, ask the model once.

It satisfies the ``Pipeline`` interface, so the evaluation harness can score it as it is.
Nothing here prints or logs the question, the retrieved text or the answer.
"""

from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from src.common.types import Answer
from src.generation.answer import ABSTAIN_REPLY, build_prompt, is_abstention
from src.generation.llm import LLM, llm_cost_usd
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import Embedder, cost_usd
from src.retrieval.vector import SearchHit, as_retrieved, search

TOP_K = 5


@dataclass
class Usage:
    """Tokens used so far, so any run can report what it cost."""

    questions: int = 0
    embedding_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0

    def cost_usd(self, llm_model: str) -> float | None:
        """Estimated dollars so far, or None if the answer model's price is not known."""
        answering = llm_cost_usd(llm_model, self.llm_input_tokens, self.llm_output_tokens)
        return None if answering is None else answering + cost_usd(self.embedding_tokens)


@dataclass(frozen=True)
class Reply:
    answer: Answer
    hits: list[SearchHit]  # the retrieved chunks, with their text and distances


class NaivePipeline:
    """Answers questions about one workspace's documents."""

    name = "naive"

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        workspace_id: str,
        embedder: Embedder,
        llm: LLM,
        k: int = TOP_K,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        if not workspace_id:
            raise ValueError("workspace_id is required")
        self._session_factory = session_factory
        self._workspace_id = workspace_id
        self._embedder = embedder
        self._llm = llm
        self._k = k
        self._embedding_model = embedding_model
        self.usage = Usage()

    def respond(self, question: str) -> Reply:
        """Answer a question and also return the retrieved chunks (with their text)."""
        if not question.strip():
            raise ValueError("the question is empty")
        self.usage.questions += 1

        embedded = self._embedder.embed_batch([question])
        self.usage.embedding_tokens += embedded.billed_tokens  # counted as soon as it is paid for
        with self._session_factory() as session:
            hits = search(
                session,
                workspace_id=self._workspace_id,
                query_embedding=embedded.vectors[0],
                embedding_model=self._embedding_model,
                k=self._k,
            )
        if not hits:  # nothing stored for this workspace: do not ask the model to guess
            return Reply(Answer(text=ABSTAIN_REPLY, abstained=True, chunks=[]), [])

        system, user = build_prompt(question, hits)
        result = self._llm.generate(system, user)
        self.usage.llm_input_tokens += result.input_tokens
        self.usage.llm_output_tokens += result.output_tokens

        answer = Answer(
            text=result.text,
            abstained=is_abstention(result.text),
            chunks=as_retrieved(hits),
        )
        return Reply(answer, hits)

    def answer(self, question: str) -> Answer:
        return self.respond(question).answer

    def cost_so_far(self) -> float | None:
        """Estimated dollars spent so far (None if the answer model's price is unknown)."""
        return self.usage.cost_usd(self._llm.model)
