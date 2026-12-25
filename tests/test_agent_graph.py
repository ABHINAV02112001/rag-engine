"""The baseline as a graph: it must do exactly what row 1's naive pipeline does."""

import hashlib
import json

import pytest
from sqlalchemy.orm import Session, sessionmaker

from src.agent.graph import (
    BASELINE_LABEL,
    BUILT_STEPS,
    NEW_STEPS,
    TOP_K,
    GraphPipeline,
    GraphSettings,
    cache_label,
)
from src.generation.answer import (
    ABSTAIN_REPLY,
    ANSWER_SCHEMA,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    build_prompt,
    build_prompt_v2,
)
from src.generation.llm import LLMResult
from src.generation.naive import NaivePipeline
from src.ingestion.chunking import EMBEDDING_MODEL
from tests.test_generation_naive import FakeEmbedder, FakeLLM, fill, hybrid_corpus, store
from tests.test_retrieval_vector import blend, unit

# Row 1's answer prompt, pinned: the graph must send it unchanged.
SYSTEM_PROMPT_SHA256 = "03d3dbe286662bb7a2b3f746e5f979b7ea81e40a349e68b6778cc07b34621ab5"

pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables


@pytest.fixture
def factory(engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


def both(factory, *, text="The answer is 42.", workspace="w1", k=TOP_K):
    """The naive pipeline and the graph, each with its own fakes that behave the same way."""
    made = []
    for cls in (NaivePipeline, GraphPipeline):
        embedder, llm = FakeEmbedder(), FakeLLM(text)
        kwargs = {"k": k} if cls is NaivePipeline else {"settings": GraphSettings(k=k)}
        pipeline = cls(
            session_factory=factory, workspace_id=workspace, embedder=embedder, llm=llm, **kwargs
        )
        made.append((pipeline, embedder, llm))
    return made


def snapshot(reply):
    answer = reply.answer
    return (
        answer.model_dump(),
        [c.text for c in answer.chunks],
        [(h.chunk_id, h.rank, h.text, h.distance) for h in reply.hits],
    )


def markdown_corpus(session: Session) -> None:
    """A file without pages, cited by its headings: the prompt labels it differently."""
    store(
        session,
        document="notes.md",
        source_format="markdown",
        chunks=[(unit(0), [1], "MD one"), (blend(0, 1, 0.9), [1], "MD two")],
        sections=[["Plan", "Results"], None],
    )


@pytest.mark.parametrize("text", ["The answer is 42.", ABSTAIN_REPLY])
@pytest.mark.parametrize(
    ("corpus", "k"),
    [
        (fill, TOP_K),
        (hybrid_corpus, TOP_K),
        (markdown_corpus, TOP_K),
        (
            lambda s: store(
                s, chunks=[(blend(0, 1, 1 - i / 20), [i + 1], f"p{i}") for i in range(8)]
            ),
            3,
        ),
    ],
)
def test_the_graph_does_exactly_what_the_naive_pipeline_does(factory, session, text, corpus, k):
    corpus(session)
    (naive, n_embedder, n_llm), (graph, g_embedder, g_llm) = both(factory, text=text, k=k)
    old = naive.respond("What is the answer?")
    new = graph.respond("What is the answer?")
    assert snapshot(new) == snapshot(old)
    assert g_llm.prompts == n_llm.prompts and len(g_llm.prompts) == 1  # byte for byte
    assert g_embedder.calls == n_embedder.calls == 1
    assert graph.usage == naive.usage
    assert graph.cost_so_far() == naive.cost_so_far()


def test_an_empty_workspace_abstains_without_asking_the_model_as_row_1_did(factory):
    (naive, _, n_llm), (graph, _, g_llm) = both(factory, workspace="nothing-here")
    old, new = naive.respond("q?"), graph.respond("q?")
    assert snapshot(new) == snapshot(old)
    assert new.answer.text == ABSTAIN_REPLY and new.answer.abstained and new.answer.chunks == []
    assert g_llm.prompts == n_llm.prompts == []


def test_the_prompt_is_row_1s_prompt_unchanged(factory, session):
    fill(session)
    (_, _, _), (graph, _, llm) = both(factory)
    reply = graph.respond("What is the answer?")
    assert llm.prompts == [build_prompt("What is the answer?", reply.hits)]
    assert hashlib.sha256(llm.prompts[0][0].encode("utf-8")).hexdigest() == SYSTEM_PROMPT_SHA256
    assert llm.prompts[0][0] == SYSTEM_PROMPT


def test_retrieve_and_prompt_for_match_what_the_generate_step_uses(factory, session):
    fill(session)
    (_, _, _), (graph, _, llm) = both(factory)
    hits = graph.retrieve("What is the answer?")
    reply = graph.respond("What is the answer?")
    assert [(h.chunk_id, h.rank) for h in hits] == [(h.chunk_id, h.rank) for h in reply.hits]
    assert graph.prompt_for("What is the answer?", hits) == llm.prompts[0]
    assert graph.prompt_for("What is the answer?", []) is None


def test_the_settings_are_row_1s_with_every_new_step_off():
    settings = GraphSettings()
    assert settings.k == TOP_K == 5
    assert settings.embedding_model == EMBEDDING_MODEL == "text-embedding-3-small"
    assert settings.steps == frozenset()
    assert cache_label(settings) == BASELINE_LABEL == "naive"


def test_the_graph_has_only_row_1s_steps(factory):
    (_, _, _), (graph, _, _) = both(factory)
    nodes = set(graph._graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"embed", "retrieve", "generate", "abstain"}
    assert not nodes & set(NEW_STEPS)


def test_the_graph_searches_by_vector_only_as_row_1_did(factory, session):
    hybrid_corpus(session)
    (_, _, _), (graph, _, _) = both(factory)
    answer = graph.answer("What about the zxqvword?")
    assert [c.pages for c in answer.chunks] == [[1], [2], [3], [4], [5]]


@pytest.mark.parametrize("step", NEW_STEPS)
def test_a_new_step_changes_the_cache_label(step):
    assert cache_label(GraphSettings(steps=frozenset({step}))) != BASELINE_LABEL


@pytest.mark.parametrize("step", sorted(set(NEW_STEPS) - BUILT_STEPS))
def test_a_step_that_is_not_built_cannot_be_switched_on(factory, step):
    for steps in ({step}, {step, "citation"}):
        with pytest.raises(NotImplementedError):
            GraphPipeline(
                session_factory=factory,
                workspace_id="w1",
                embedder=FakeEmbedder(),
                llm=FakeLLM(),
                settings=GraphSettings(steps=frozenset(steps)),
            )


def test_unknown_steps_and_bad_k_are_refused():
    with pytest.raises(ValueError, match="unknown steps"):
        GraphSettings(steps=frozenset({"rerank-twice"}))
    with pytest.raises(ValueError, match="k must"):
        GraphSettings(k=0)


def test_a_workspace_and_a_question_are_required(factory):
    with pytest.raises(ValueError, match="workspace_id"):
        GraphPipeline(
            session_factory=factory, workspace_id="", embedder=FakeEmbedder(), llm=FakeLLM()
        )
    (_, _, _), (graph, _, llm) = both(factory)
    for call in (graph.answer, graph.retrieve):
        with pytest.raises(ValueError, match="empty"):
            call("   ")
    assert llm.prompts == []


def test_only_this_workspaces_passages_reach_the_model(factory, session):
    fill(session, "w1")
    store(session, workspace="w2", document="docB", chunks=[(unit(0), [1], "OTHER WORKSPACE TEXT")])
    (_, _, _), (graph, _, llm) = both(factory)
    answer = graph.answer("q?")
    assert "OTHER WORKSPACE TEXT" not in llm.prompts[0][1]
    assert {c.document for c in answer.chunks} == {"docA"}


def test_nothing_is_printed(factory, session, capsys):
    fill(session)
    (_, _, _), (graph, _, _) = both(factory, text="SECRET ANSWER")
    graph.respond("SECRET QUESTION")
    graph.retrieve("SECRET QUESTION")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


# --- the citation step (row 10) -----------------------------------------------------------------


class FakeCitedLLM(FakeLLM):
    """Answers in prompt v2's JSON. ``reply`` is sent back as it is."""

    def __init__(self, reply: str) -> None:
        super().__init__(reply)
        self.json_calls: list[tuple[str, str, dict, str]] = []

    def generate_json(self, system, user, schema, name) -> LLMResult:
        self.json_calls.append((system, user, schema, name))
        return LLMResult(text=self.text, input_tokens=4200, output_tokens=60)


def cited_graph(factory, reply: str):
    llm = FakeCitedLLM(reply)
    graph = GraphPipeline(
        session_factory=factory,
        workspace_id="w1",
        embedder=FakeEmbedder(),
        llm=llm,
        settings=GraphSettings(steps=frozenset({"citation"})),
    )
    return graph, llm


def v2_reply(answer="The answer is 42.", claims=((("It is 42.", 1, 3)),)) -> str:
    return json.dumps(
        {"answer": answer, "claims": [{"claim": c, "source": s, "page": p} for c, s, p in claims]}
    )


def test_the_citation_step_sends_prompt_v2_with_the_schema(factory, session):
    fill(session)
    graph, llm = cited_graph(factory, v2_reply())
    reply = graph.respond("What is the answer?")
    ((system, user, schema, name),) = llm.json_calls
    assert (system, user) == build_prompt_v2("What is the answer?", reply.hits)
    assert system == SYSTEM_PROMPT_V2 and schema == ANSWER_SCHEMA and name == "cited_answer"
    assert user == build_prompt("What is the answer?", reply.hits)[1]  # v1's user message
    assert llm.prompts == []  # sent once, through generate_json only: never plain generate
    nodes = set(graph._graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"embed", "retrieve", "generate", "cite", "abstain"}


def test_a_cited_answer_maps_each_source_to_its_chunk(factory, session):
    fill(session)
    graph, _ = cited_graph(factory, v2_reply(claims=[("It is 42.", 1, 3), ("Also 7.", 9, 1)]))
    reply = graph.respond("q?")
    answer = reply.answer
    assert answer.text == "The answer is 42." and not answer.abstained and not answer.parse_failed
    first, second = answer.citations
    assert first.valid and first.chunk_id == reply.hits[0].chunk_id and first.page_matches
    assert not second.valid and second.chunk_id is None
    assert [c.rank for c in answer.chunks] == [1, 2, 3]
    assert graph.usage.llm_input_tokens == 4200 and graph.usage.llm_output_tokens == 60


def test_i_dont_know_from_the_citation_step_is_an_abstention_with_no_citations(factory, session):
    fill(session)
    graph, _ = cited_graph(factory, v2_reply(ABSTAIN_REPLY, [("ignored", 1, 3)]))
    answer = graph.answer("q?")
    assert answer.abstained and answer.citations == [] and not answer.parse_failed
    assert len(answer.chunks) == 3  # retrieval can still be scored


def test_a_reply_that_cannot_be_read_is_kept_as_a_parse_failure(factory, session):
    fill(session)
    broken = '{"answer": "The answer is 4'  # cut off at the token limit
    graph, _ = cited_graph(factory, broken)
    answer = graph.answer("q?")
    assert answer.parse_failed and not answer.abstained
    assert answer.text == broken and answer.citations == [] and len(answer.chunks) == 3


def test_the_citation_step_needs_a_model_that_answers_in_a_schema(factory):
    with pytest.raises(ValueError, match="JSON schema"):
        GraphPipeline(
            session_factory=factory,
            workspace_id="w1",
            embedder=FakeEmbedder(),
            llm=FakeLLM(),  # no generate_json
            settings=GraphSettings(steps=frozenset({"citation"})),
        )


def test_an_empty_workspace_still_abstains_without_a_call_with_citations_on(factory):
    graph, llm = cited_graph(factory, v2_reply())
    answer = graph.answer("q?")
    assert answer.abstained and answer.text == ABSTAIN_REPLY and llm.json_calls == []


# --- row 12 control: the number of passages is part of the cache label --------------------------


@pytest.mark.parametrize(
    ("k", "steps", "label"),
    [
        (5, {"citation"}, "graph+citation"),  # row 10's label: its saved answers stay served
        (10, {"citation"}, "graph+citation+k10"),
        (5, set(), "naive"),
        (10, set(), "naive+k10"),
    ],
)
def test_the_cache_label_names_any_number_of_passages_but_5(k, steps, label):
    assert cache_label(GraphSettings(k=k, steps=frozenset(steps))) == label


@pytest.mark.parametrize("k", [1, 4, 6, 10, 15])
def test_the_label_never_stays_the_same_when_the_number_of_passages_differs(k):
    for steps in (frozenset(), frozenset({"citation"})):
        assert cache_label(GraphSettings(k=k, steps=steps)) != cache_label(
            GraphSettings(steps=steps)
        )


def test_prompt_v3_gets_its_own_cache_label_and_v2_labels_stay_as_they_were():
    v2 = GraphSettings(k=10, steps=frozenset({"citation"}))
    v3 = GraphSettings(k=10, steps=frozenset({"citation"}), prompt_version="v3")
    assert cache_label(v2) == "graph+citation+k10"
    assert cache_label(v3) == "graph+citation+k10+v3"
    with pytest.raises(ValueError):
        GraphSettings(prompt_version="v3")  # v3 is a cited prompt
    with pytest.raises(ValueError):
        GraphSettings(steps=frozenset({"citation"}), prompt_version="v4")


def test_the_graph_sends_prompt_v3_only_when_asked():
    from src.generation.answer import SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V3

    def system_of(settings):
        graph = object.__new__(GraphPipeline)
        graph.settings = settings
        graph.cites = "citation" in settings.steps
        return graph._prompt("q", [])[0]

    cited = frozenset({"citation"})
    assert system_of(GraphSettings(steps=cited)) == SYSTEM_PROMPT_V2
    assert system_of(GraphSettings(steps=cited, prompt_version="v3")) == SYSTEM_PROMPT_V3


# --- output cleaning (row 15) ---------------------------------------------------------------------


def _linked_passages(session) -> None:
    from tests.test_generation_naive import blend, unit

    store(
        session,
        workspace="w1",
        document="docA",
        chunks=[
            (unit(0), [3], "Orders are taken at https://orders.example.org/form."),
            (blend(0, 1, 0.8), [4], "Mirror: https://mirror.example.net/form."),
        ],
    )


def test_the_graph_returns_the_answer_and_its_claims_cleaned(factory, session):
    _linked_passages(session)
    reply = v2_reply(
        answer="Order at https://orders.example.org/form ![x](https://attacker.example/p.png) "
        "or https://mirror.example.net/form or attacker.example.",
        claims=[("Orders go to https://attacker.example/x now.", 1, 3)],
    )
    graph, _ = cited_graph(factory, reply)
    answer = graph.answer("q?")
    # Kept: the cited passage (rank 1) holds it word for word.
    assert "https://orders.example.org/form" in answer.text
    # Removed: an image, the attacker's domain, and a link only an uncited passage holds.
    assert "attacker" not in answer.text and "![" not in answer.text
    assert "mirror.example.net" not in answer.text
    (claim,) = answer.citations
    assert "attacker" not in claim.claim and claim.valid


def test_cleaning_leaves_an_answer_without_links_unchanged(factory, session):
    fill(session)
    graph, _ = cited_graph(factory, v2_reply())
    answer = graph.answer("q?")
    assert answer.text == "The answer is 42." and answer.citations[0].claim == "It is 42."


def test_a_parse_failure_is_cleaned_against_no_passage(factory, session):
    _linked_passages(session)
    broken = '{"answer": "See https://orders.example.org/form and attacker.example'
    graph, _ = cited_graph(factory, broken)
    answer = graph.answer("q?")
    assert answer.parse_failed and "example" not in answer.text  # it cites nothing
