"""Row 1's pipeline as a LangGraph graph of steps: embed, retrieve, then generate or abstain.

This is Phase 4 step 2, "the baseline as a graph": the same pipeline as
``src/generation/naive.py`` (vector search, top 5, one call to the answer model), split into named
steps so that later rows can add theirs (route, rewrite, citation, verify, retry). Every new step
is off and none is built yet. Each step calls the same functions the naive pipeline calls
(``search``, ``build_prompt``, ``is_abstention``, ``as_retrieved``); no prompt text lives here.

Nothing here prints or logs the question, the retrieved text or the answer.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session, sessionmaker

from src.common.types import Answer
from src.generation.answer import ABSTAIN_REPLY, build_prompt, is_abstention
from src.generation.llm import LLM
from src.generation.naive import TOP_K, Reply, Usage
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import Embedder
from src.retrieval.vector import SearchHit, as_retrieved, search

# The steps later rows may add. None is built yet, so none can be switched on.
NEW_STEPS = ("route", "rewrite", "citation", "verify", "retry")

# The answer-cache label of the graph with every new step off. It is the naive pipeline's label on
# purpose: the claim under test is that this graph IS row 1's pipeline, so it must find row 1's
# saved answers. A graph with any step on gets another label (see ``cache_label``).
BASELINE_LABEL = "naive"


@dataclass(frozen=True)
class GraphSettings:
    """What the graph is made of. The defaults are row 1's settings, with every new step off."""

    k: int = TOP_K
    embedding_model: str = EMBEDDING_MODEL
    steps: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be at least 1")
        unknown = set(self.steps) - set(NEW_STEPS)
        if unknown:
            raise ValueError(f"unknown steps: {sorted(unknown)}; the steps are {list(NEW_STEPS)}")


def cache_label(settings: GraphSettings) -> str:
    """The answer-cache label: "naive" only while every new step is off."""
    if not settings.steps:
        return BASELINE_LABEL
    return "graph+" + "+".join(sorted(settings.steps))


class GraphState(TypedDict, total=False):
    question: str
    vector: list[float]
    hits: list[SearchHit]
    answer: Answer


class GraphPipeline:
    """Answers questions about one workspace's documents, step by step, as row 1 did."""

    name = "graph"

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        workspace_id: str,
        embedder: Embedder,
        llm: LLM,
        settings: GraphSettings | None = None,
    ) -> None:
        if not workspace_id:
            raise ValueError("workspace_id is required")
        self.settings = settings or GraphSettings()
        if self.settings.steps:
            raise NotImplementedError(
                f"steps {sorted(self.settings.steps)} are not built yet; row 1's graph has none"
            )
        self._session_factory = session_factory
        self._workspace_id = workspace_id
        self._embedder = embedder
        self._llm = llm
        self.usage = Usage()
        self._graph = self._build(answer=True)
        self._search_graph = self._build(answer=False)

    # --- the steps ---------------------------------------------------------------------------

    def _embed(self, state: GraphState) -> dict[str, Any]:
        embedded = self._embedder.embed_batch([state["question"]])
        self.usage.embedding_tokens += embedded.billed_tokens  # counted as soon as it is paid for
        return {"vector": embedded.vectors[0]}

    def _retrieve(self, state: GraphState) -> dict[str, Any]:
        with self._session_factory() as session:
            hits = search(
                session,
                workspace_id=self._workspace_id,
                query_embedding=state["vector"],
                embedding_model=self.settings.embedding_model,
                k=self.settings.k,
            )
        return {"hits": hits}

    def _generate(self, state: GraphState) -> dict[str, Any]:
        system, user = self._prompt(state["question"], state["hits"])
        result = self._llm.generate(system, user)
        self.usage.llm_input_tokens += result.input_tokens
        self.usage.llm_output_tokens += result.output_tokens
        answer = Answer(
            text=result.text,
            abstained=is_abstention(result.text),
            chunks=as_retrieved(state["hits"]),
        )
        return {"answer": answer}

    def _abstain(self, state: GraphState) -> dict[str, Any]:
        # Nothing stored for this workspace: do not ask the model to guess.
        return {"answer": Answer(text=ABSTAIN_REPLY, abstained=True, chunks=[])}

    @staticmethod
    def _prompt(question: str, hits: Sequence[SearchHit]) -> tuple[str, str]:
        """The (system, user) messages the generate step sends: row 1's, unchanged."""
        return build_prompt(question, hits)

    @staticmethod
    def _after_retrieve(state: GraphState) -> str:
        return "generate" if state["hits"] else "abstain"

    def _build(self, *, answer: bool) -> Any:
        graph = StateGraph(GraphState)
        graph.add_node("embed", self._embed)
        graph.add_node("retrieve", self._retrieve)
        graph.add_edge(START, "embed")
        graph.add_edge("embed", "retrieve")
        if answer:
            graph.add_node("generate", self._generate)
            graph.add_node("abstain", self._abstain)
            graph.add_conditional_edges("retrieve", self._after_retrieve, ["generate", "abstain"])
            graph.add_edge("generate", END)
            graph.add_edge("abstain", END)
        else:
            graph.add_edge("retrieve", END)
        return graph.compile()

    # --- what callers use -------------------------------------------------------------------

    def respond(self, question: str) -> Reply:
        """Answer a question and also return the retrieved chunks (with their text)."""
        if not question.strip():
            raise ValueError("the question is empty")
        self.usage.questions += 1
        state = self._graph.invoke({"question": question})
        return Reply(state["answer"], state["hits"])

    def answer(self, question: str) -> Answer:
        return self.respond(question).answer

    def retrieve(self, question: str) -> list[SearchHit]:
        """Run only the embed and retrieve steps: the chunks the generate step would be given."""
        if not question.strip():
            raise ValueError("the question is empty")
        state = self._search_graph.invoke({"question": question})
        return list(state["hits"])

    def prompt_for(self, question: str, hits: Sequence[SearchHit]) -> tuple[str, str] | None:
        """The prompt the generate step would send for these chunks; None if it would abstain."""
        return self._prompt(question, hits) if hits else None

    def cost_so_far(self) -> float | None:
        """Estimated dollars spent so far (None if the answer model's price is unknown)."""
        return self.usage.cost_usd(self._llm.model)
