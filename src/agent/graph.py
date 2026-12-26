"""The answering pipeline as a LangGraph graph: embed the question, retrieve the closest passages,
have the model answer, then tie each claim to the passage it cites and clean the answer.

The app and the question command run it with ``PIPELINE_SETTINGS`` (src/ask.py): the 10 closest
passages, prompt v2 and the citation step. If the workspace holds no passage, it replies "I don't
know" without calling the model.

Built with no settings, the graph is row 1's baseline instead (5 passages, prompt v1, no
citations), which the evaluation compares with ``src/generation/naive.py``. Both call the same
functions, and no prompt text lives here. Row numbers are those of eval/ablation.md.

Nothing here prints or logs the question, the retrieved text or the answer.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session, sessionmaker

from src.common.types import Answer
from src.generation.answer import (
    ABSTAIN_REPLY,
    ANSWER_SCHEMA,
    ANSWER_SCHEMA_NAME,
    build_prompt,
    build_prompt_v2,
    build_prompt_v3,
    cite,
    is_abstention,
    parse_cited_reply,
)
from src.generation.llm import LLM, LLMResult, llm_cost_usd
from src.generation.sanitize import clean_answer
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import Embedder, cost_usd
from src.retrieval.vector import SearchHit, as_retrieved, search

TOP_K = 5  # row 1's number of passages, the default; the shipped settings ask for 10

# "citation" (row 10) is the one step that exists, and the app uses it. The other four are names
# only: they were never built, reproduce no published result, and the app does not use them. They
# stay so that asking for one is refused.
NEW_STEPS = ("route", "rewrite", "citation", "verify", "retry")
BUILT_STEPS = frozenset({"citation"})

# The answer-cache label of the graph with every new step off. It is the naive pipeline's label on
# purpose: the claim under test is that this graph IS row 1's pipeline, so it must find row 1's
# saved answers. A graph with any step on gets another label (see ``cache_label``).
BASELINE_LABEL = "naive"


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


@dataclass(frozen=True)
class GraphSettings:
    """What the graph is made of. The defaults are row 1's settings, with every new step off."""

    k: int = TOP_K
    embedding_model: str = EMBEDDING_MODEL
    steps: frozenset[str] = field(default_factory=frozenset)
    # The answer prompt when the citation step is on. The app uses "v2". "v3" (the passages
    # wrapped in tags and declared untrusted) is kept only to reproduce arms C and D of the
    # red-team set (rows 14 and 15).
    prompt_version: str = "v2"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be at least 1")
        if self.prompt_version not in ("v2", "v3"):
            raise ValueError(f"unknown prompt version {self.prompt_version!r}")
        if self.prompt_version != "v2" and "citation" not in self.steps:
            raise ValueError("prompt v3 needs the citation step")
        unknown = set(self.steps) - set(NEW_STEPS)
        if unknown:
            raise ValueError(f"unknown steps: {sorted(unknown)}; the steps are {list(NEW_STEPS)}")


def cache_label(settings: GraphSettings) -> str:
    """The answer-cache label: "naive" only while every new step is off and k is row 1's 5.

    Any other number of passages is named in the label ("graph+citation+k10"), so answers
    written from a different number of passages are never served to each other.
    """
    label = BASELINE_LABEL if not settings.steps else "graph+" + "+".join(sorted(settings.steps))
    if settings.k != TOP_K:
        label += f"+k{settings.k}"
    if settings.prompt_version != "v2":  # v2's labels stay as they were
        label += f"+{settings.prompt_version}"
    return label


class GraphState(TypedDict, total=False):
    question: str
    vector: list[float]
    hits: list[SearchHit]
    reply: LLMResult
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
        unbuilt = self.settings.steps - BUILT_STEPS
        if unbuilt:
            raise NotImplementedError(f"steps {sorted(unbuilt)} were never built")
        self.cites = "citation" in self.settings.steps
        if self.cites and not callable(getattr(llm, "generate_json", None)):
            raise ValueError("the citation step needs a model that can answer in a JSON schema")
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
        if self.cites:
            result = self._llm.generate_json(  # type: ignore[attr-defined]  # checked in __init__
                system, user, ANSWER_SCHEMA, ANSWER_SCHEMA_NAME
            )
        else:
            result = self._llm.generate(system, user)
        self.usage.llm_input_tokens += result.input_tokens
        self.usage.llm_output_tokens += result.output_tokens
        if self.cites:
            return {"reply": result}  # read by the cite step
        answer = Answer(
            text=result.text,
            abstained=is_abstention(result.text),
            chunks=as_retrieved(state["hits"]),
        )
        return {"answer": answer}

    def _cite(self, state: GraphState) -> dict[str, Any]:
        """Read the v2 reply: the answer, and each claim mapped to the passage it cites, then
        clean it (``src/generation/sanitize.py``).

        A reply that does not fit the schema is kept as a parse failure: its raw text is the
        answer text, it is not an abstention, and it has no citations. It is cleaned too, against
        no passage, since it cites none.
        """
        reply = parse_cited_reply(state["reply"].text)
        chunks = as_retrieved(state["hits"])
        if reply.claims is None:
            answer = Answer(text=reply.answer, chunks=chunks, parse_failed=True)
        else:
            abstained = is_abstention(reply.answer)
            citations = [] if abstained else cite(reply.claims, state["hits"])
            answer = Answer(
                text=reply.answer, abstained=abstained, chunks=chunks, citations=citations
            )
        # Output cleaning (row 15): every image, and every link, URL or domain that no passage
        # the answer cites holds word for word, is removed from the answer and from each claim
        # before the answer leaves the graph.
        return {"answer": clean_answer(answer).answer}

    def _abstain(self, state: GraphState) -> dict[str, Any]:
        # Nothing stored for this workspace: do not ask the model to guess.
        return {"answer": Answer(text=ABSTAIN_REPLY, abstained=True, chunks=[])}

    def _prompt(self, question: str, hits: Sequence[SearchHit]) -> tuple[str, str]:
        """The (system, user) messages the generate step sends: row 1's, or prompt v2 when the
        citation step is on (v1's user message with the v2 system prompt), or prompt v3 when the
        settings ask for it (the passages wrapped in tags and declared untrusted)."""
        if self.cites and self.settings.prompt_version == "v3":
            return build_prompt_v3(question, hits)
        if self.cites:
            return build_prompt_v2(question, hits)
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
            if self.cites:
                graph.add_node("cite", self._cite)
                graph.add_edge("generate", "cite")
                graph.add_edge("cite", END)
            else:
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
