import pytest
from sqlalchemy.orm import Session, sessionmaker

from eval.datasets import EvalQuestion
from eval.experiments.hybrid import hybrid_search
from eval.metrics import summarize
from eval.run import build_naive_pipeline, evaluate
from src.agent.graph import TOP_K
from src.common.models import EMBEDDING_DIMENSIONS
from src.common.types import Answer
from src.generation.answer import ABSTAIN_REPLY, SYSTEM_PROMPT
from src.generation.llm import LLMError, LLMResult
from src.generation.naive import NaivePipeline
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import EmbeddingError, EmbeddingResult
from tests.test_retrieval_vector import blend, unit
from tests.test_retrieval_vector import store as store_chunks


def store(session, **kwargs):
    """Store test chunks under the embedding model the pipeline searches for."""
    kwargs.setdefault("model", EMBEDDING_MODEL)
    return store_chunks(session, **kwargs)


pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables


class FakeEmbedder:
    """Every question embeds to the same direction (axis 0). Billed 12 tokens each time."""

    model = "text-embedding-3-small"

    def __init__(self, error: Exception | None = None) -> None:
        self.error, self.calls = error, 0

    def embed_batch(self, texts) -> EmbeddingResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return EmbeddingResult(vectors=[unit(0) for _ in texts], billed_tokens=12)


class FakeLLM:
    model = "gpt-6.1-terra"

    def __init__(self, text: str = "The answer is 42.", error: Exception | None = None) -> None:
        self.text, self.error = text, error
        self.prompts: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> LLMResult:
        self.prompts.append((system, user))
        if self.error is not None:
            raise self.error
        return LLMResult(text=self.text, input_tokens=4000, output_tokens=20)


@pytest.fixture
def factory(engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


def pipeline(factory, *, embedder=None, llm=None, workspace="w1", k=TOP_K) -> NaivePipeline:
    return NaivePipeline(
        session_factory=factory,
        workspace_id=workspace,
        embedder=embedder or FakeEmbedder(),
        llm=llm or FakeLLM(),
        k=k,
    )


def fill(session: Session, workspace: str = "w1") -> None:
    store(
        session,
        workspace=workspace,
        document="docA",
        chunks=[
            (unit(0), [3], "CLOSEST passage"),
            (blend(0, 1, 0.8), [4, 5], "SECOND passage"),
            (blend(0, 2, 0.5), [9], "THIRD passage"),
        ],
    )


# --- answering ------------------------------------------------------------------------------


def test_an_answer_comes_back_with_the_retrieved_chunks_ranked(factory, session) -> None:
    fill(session)
    answer = pipeline(factory).answer("What is the answer?")
    assert answer.text == "The answer is 42." and answer.abstained is False
    assert [(c.document, c.pages, c.rank) for c in answer.chunks] == [
        ("docA", [3], 1),
        ("docA", [4, 5], 2),
        ("docA", [9], 3),
    ]


def test_the_model_sees_the_closest_passage_first_and_the_question_last(factory, session) -> None:
    fill(session)
    llm = FakeLLM()
    pipeline(factory, llm=llm).answer("What is the answer?")
    ((system, user),) = llm.prompts
    assert system == SYSTEM_PROMPT
    assert user.index("CLOSEST passage") < user.index("SECOND passage") < user.index("THIRD")
    assert "[Source 1: docA, page 3]" in user and "[Source 2: docA, pages 4-5]" in user
    assert user.endswith("Question: What is the answer?")


def test_only_this_workspaces_passages_reach_the_model(factory, session) -> None:
    fill(session, "w1")
    store(session, workspace="w2", document="docB", chunks=[(unit(0), [1], "OTHER WORKSPACE TEXT")])
    llm = FakeLLM()
    answer = pipeline(factory, llm=llm).answer("q?")
    assert "OTHER WORKSPACE TEXT" not in llm.prompts[0][1]
    assert {c.document for c in answer.chunks} == {"docA"}


def test_only_k_passages_are_used(factory, session) -> None:
    store(session, chunks=[(blend(0, 1, 1 - i / 20), [i + 1], f"p{i}") for i in range(8)])
    answer = pipeline(factory, k=3).answer("q?")
    assert len(answer.chunks) == 3


def hybrid_corpus(session: Session) -> None:
    """Six chunks close to the question, and one far away that is the only one with a rare word."""
    near = [(blend(0, i, 0.95 - 0.02 * i), [i], f"FILLER {i}") for i in range(1, 7)]
    store(session, chunks=[*near, (unit(9), [20], "the zxqvword passage")])


def test_vector_retrieval_is_the_default_and_ignores_the_question_words(factory, session) -> None:
    hybrid_corpus(session)
    answer = pipeline(factory).answer("What about the zxqvword?")
    assert [c.pages for c in answer.chunks] == [[1], [2], [3], [4], [5]]


def test_hybrid_retrieval_also_uses_the_question_words(factory, session) -> None:
    hybrid_corpus(session)
    llm = FakeLLM()
    answer = NaivePipeline(
        session_factory=factory,
        workspace_id="w1",
        embedder=FakeEmbedder(),
        llm=llm,
        retriever=hybrid_search,
    ).answer("What about the zxqvword?")
    assert answer.chunks[0].pages == [20]  # found by both lists: first in keyword, 7th in vector
    assert [c.rank for c in answer.chunks] == [1, 2, 3, 4, 5]
    assert "the zxqvword passage" in llm.prompts[0][1]


def test_the_evaluation_refuses_a_search_the_baseline_cannot_answer_from() -> None:
    with pytest.raises(ValueError, match="vector or hybrid"):
        build_naive_pipeline(
            workspace="w1",
            settings=None,
            sessions=None,
            cache=None,
            k=5,
            llm=FakeLLM(),
            remaining_usd=1.0,
            read_only=True,
            retrieval="rerank",
        )


def test_the_answer_object_holds_no_passage_text(factory, session) -> None:
    fill(session)
    dumped = pipeline(factory).answer("q?").model_dump_json()
    assert "CLOSEST passage" not in dumped  # score files built from it cannot leak document text


def test_the_chunks_carry_their_id_and_text_in_memory_for_the_faithfulness_check(
    factory, session
) -> None:
    fill(session)
    answer = pipeline(factory).answer("q?")
    assert [c.text for c in answer.chunks] == ["CLOSEST passage", "SECOND passage", "THIRD passage"]
    assert all(isinstance(c.chunk_id, int) for c in answer.chunks)
    dumped = answer.model_dump()["chunks"][0]
    assert "chunk_id" in dumped and "text" not in dumped  # the id is saved, the text is not


# --- abstaining -----------------------------------------------------------------------------


def test_an_i_dont_know_reply_is_an_abstention_but_keeps_its_chunks(factory, session) -> None:
    fill(session)
    answer = pipeline(factory, llm=FakeLLM(ABSTAIN_REPLY)).answer("q?")
    assert answer.abstained is True
    assert len(answer.chunks) == 3  # retrieval can still be scored


def test_an_empty_workspace_abstains_without_asking_the_model(factory) -> None:
    llm, embedder = FakeLLM(), FakeEmbedder()
    answer = pipeline(factory, embedder=embedder, llm=llm, workspace="nothing-here").answer("q?")
    assert answer.abstained and answer.chunks == [] and answer.text == ABSTAIN_REPLY
    assert llm.prompts == []  # no passages, so the model is not asked to guess
    assert embedder.calls == 1


# --- bad input and failures -----------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_an_empty_question_is_refused_before_anything_is_called(factory, question) -> None:
    embedder, llm = FakeEmbedder(), FakeLLM()
    p = pipeline(factory, embedder=embedder, llm=llm)
    with pytest.raises(ValueError):
        p.answer(question)
    assert embedder.calls == 0 and llm.prompts == [] and p.usage.questions == 0


def test_a_workspace_is_required(factory) -> None:
    with pytest.raises(ValueError):
        pipeline(factory, workspace="")


def test_an_embedding_failure_stops_before_the_model(factory, session) -> None:
    fill(session)
    llm = FakeLLM()
    broken = FakeEmbedder(error=EmbeddingError("embedding request failed: ApiError (status 500)"))
    with pytest.raises(EmbeddingError):
        pipeline(factory, embedder=broken, llm=llm).answer("q?")
    assert llm.prompts == []


def test_money_spent_on_the_question_is_counted_even_if_the_model_then_fails(
    factory, session
) -> None:
    fill(session)
    p = pipeline(factory, llm=FakeLLM(error=LLMError("model call failed: ApiError (status 500)")))
    with pytest.raises(LLMError):
        p.answer("q?")
    assert p.usage.embedding_tokens == 12 and p.usage.llm_input_tokens == 0


# --- cost -----------------------------------------------------------------------------------


def test_usage_adds_up_over_several_questions(factory, session) -> None:
    fill(session)
    p = pipeline(factory)
    p.answer("one?")
    p.answer("two?")
    assert (p.usage.questions, p.usage.embedding_tokens) == (2, 24)
    assert (p.usage.llm_input_tokens, p.usage.llm_output_tokens) == (8000, 40)


def test_cost_so_far_combines_embedding_and_answer_costs(factory, session) -> None:
    fill(session)
    p = pipeline(factory)
    p.answer("q?")
    # 12 embedding tokens at $0.02 per million, 4,000 in at $1 and 20 out at $5 per million.
    assert p.cost_so_far() == pytest.approx(12 * 0.02e-6 + 4000 * 1e-6 + 20 * 5e-6)


def test_cost_is_unknown_for_a_model_without_a_price(factory, session) -> None:
    fill(session)
    llm = FakeLLM()
    llm.model = "some-future-model"
    p = pipeline(factory, llm=llm)
    p.answer("q?")
    assert p.cost_so_far() is None


# --- the evaluation harness can score it as it is -------------------------------------------


def test_the_harness_scores_the_pipeline_through_its_interface(factory, session) -> None:
    fill(session)
    questions = [
        EvalQuestion(
            id="q1",
            dataset="t",
            document="docA",
            question="Where is it?",
            expected_answer="42",
            pages=[3],
            type="single_fact",
        ),
        EvalQuestion(
            id="q2",
            dataset="t",
            document="docA",
            question="Where else?",
            expected_answer="42",
            pages=[9],
            type="single_fact",
        ),
        EvalQuestion(
            id="q3",
            dataset="t",
            document="docA",
            question="Not in the document?",
            expected_answer=None,
            pages=[],
            type="unanswerable",
        ),
    ]
    p = pipeline(factory, llm=FakeLLM(ABSTAIN_REPLY))
    assert isinstance(p.answer("x?"), Answer) and p.name == "naive"
    summary = summarize(evaluate(p, questions, k=5))
    assert summary["recall_at_k"] == 1.0  # both expected pages are among the 3 retrieved
    assert summary["abstain_rate_on_unanswerable"] == 1.0
    assert summary["false_abstain_rate_on_answerable"] == 1.0  # the fake model always abstains
    assert EMBEDDING_DIMENSIONS == 1536
