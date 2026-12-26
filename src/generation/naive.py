"""The naive baseline: embed the question, fetch the top 5 chunks, ask the model once.

Chunks come from vector search, as in row 1. The evaluation may hand in another search
(``retriever``) to measure it in the same pipeline; nothing else changes. It satisfies the
``Pipeline`` interface, so the evaluation harness can score it. Kept only to reproduce row 1, the
baseline of every other row (eval/notes/baseline-and-parsing.md). The app does not use this module:
it runs ``src/agent/graph.py``, whose shared types this one borrows.
Nothing here prints or logs the question, the retrieved text or the answer.
"""

from collections.abc import Callable

from sqlalchemy.orm import Session, sessionmaker

from src.agent.graph import TOP_K, Reply, Usage
from src.common.types import Answer
from src.generation.answer import ABSTAIN_REPLY, build_prompt, is_abstention
from src.generation.llm import LLM
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import Embedder
from src.retrieval.vector import SearchHit, as_retrieved, search

# A search that also reads the question's words: called as ``vector.search`` is, plus ``question``.
Retriever = Callable[..., list[SearchHit]]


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
        retriever: Retriever | None = None,  # None: vector search, as in row 1
    ) -> None:
        if not workspace_id:
            raise ValueError("workspace_id is required")
        self._session_factory = session_factory
        self._workspace_id = workspace_id
        self._embedder = embedder
        self._llm = llm
        self._k = k
        self._embedding_model = embedding_model
        self._retriever = retriever
        self.usage = Usage()

    def respond(self, question: str) -> Reply:
        """Answer a question and also return the retrieved chunks (with their text)."""
        if not question.strip():
            raise ValueError("the question is empty")
        self.usage.questions += 1

        embedded = self._embedder.embed_batch([question])
        self.usage.embedding_tokens += embedded.billed_tokens  # counted as soon as it is paid for
        with self._session_factory() as session:
            if self._retriever is not None:
                hits = self._retriever(
                    session,
                    workspace_id=self._workspace_id,
                    question=question,
                    query_embedding=embedded.vectors[0],
                    embedding_model=self._embedding_model,
                    k=self._k,
                )
            else:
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
