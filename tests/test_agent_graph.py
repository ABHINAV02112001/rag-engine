"""The baseline as a graph: it must do exactly what row 1's naive pipeline does."""

import hashlib

import pytest
from sqlalchemy.orm import Session, sessionmaker

from src.agent.graph import (
    BASELINE_LABEL,
    NEW_STEPS,
    GraphPipeline,
    GraphSettings,
    cache_label,
)
from src.generation.answer import ABSTAIN_REPLY, SYSTEM_PROMPT, build_prompt
from src.generation.naive import TOP_K, NaivePipeline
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
def test_a_new_step_changes_the_cache_label_and_cannot_be_built_yet(factory, step):
    settings = GraphSettings(steps=frozenset({step}))
    assert cache_label(settings) != BASELINE_LABEL
    with pytest.raises(NotImplementedError):
        GraphPipeline(
            session_factory=factory,
            workspace_id="w1",
            embedder=FakeEmbedder(),
            llm=FakeLLM(),
            settings=settings,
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
