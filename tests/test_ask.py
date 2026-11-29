import io

import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine

import src.ask as ask_module
from src.common.config import Settings
from src.generation.answer import ABSTAIN_REPLY
from src.generation.llm import LLMError, LLMResult
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import EmbeddingError, EmbeddingResult
from tests.test_retrieval_vector import blend, unit
from tests.test_retrieval_vector import store as store_chunks


def store(session, **kwargs):
    """Store test chunks under the embedding model the pipeline searches for."""
    kwargs.setdefault("model", EMBEDDING_MODEL)
    return store_chunks(session, **kwargs)


pytestmark = pytest.mark.usefixtures("session")  # gives every test empty tables

QUESTION = "SECRET QUESTION TEXT about revenue?"
PASSAGE = "SECRET PASSAGE TEXT in the filing."


class FakeEmbedder:
    model = "text-embedding-3-small"

    def __init__(self, key) -> None:
        pass

    def embed_batch(self, texts) -> EmbeddingResult:
        return EmbeddingResult(vectors=[unit(0) for _ in texts], billed_tokens=15)


class FakeLLM:
    model = "gpt-6.1-terra"
    text = "Revenue was $5.2 billion."
    error: Exception | None = None
    settings_seen: list = []

    def __init__(self, key, model, effort) -> None:
        FakeLLM.settings_seen.append((model, effort))

    def generate(self, system: str, user: str) -> LLMResult:
        if FakeLLM.error is not None:
            raise FakeLLM.error
        return LLMResult(text=FakeLLM.text, input_tokens=4300, output_tokens=12)


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, engine, session):
    FakeLLM.text, FakeLLM.error, FakeLLM.settings_seen = "Revenue was $5.2 billion.", None, []
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(ask_module, "make_engine", lambda: engine)
    monkeypatch.setattr(ask_module, "get_settings", lambda: settings)
    monkeypatch.setattr(ask_module, "OpenAIEmbedder", FakeEmbedder)
    monkeypatch.setattr(ask_module, "OpenAILLM", FakeLLM)
    store(
        session,
        workspace="w1",
        document="WALMART_2019_10K",
        chunks=[(unit(0), [4, 5], PASSAGE), (blend(0, 1, 0.8), [9], "another passage")],
    )
    return monkeypatch


def test_it_prints_the_answer_and_the_passages_it_was_based_on(command, capsys) -> None:
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Revenue was $5.2 billion.")
    assert "1. WALMART_2019_10K, pages 4-5  (distance 0.000)" in out
    assert "2. WALMART_2019_10K, page 9" in out
    assert "not verified against the answer" in out


def test_it_never_prints_the_question_or_the_passage_text(command, capsys) -> None:
    ask_module.main(["--workspace", "w1", QUESTION])
    out = capsys.readouterr().out
    assert "SECRET QUESTION TEXT" not in out and "SECRET PASSAGE TEXT" not in out


def test_it_shows_what_the_question_cost(command, capsys) -> None:
    ask_module.main(["--workspace", "w1", QUESTION])
    out = capsys.readouterr().out
    # 4,300 tokens in at $1 and 12 out at $5 per million, plus 15 embedding tokens.
    assert "gpt-6.1-terra: 4,300 tokens in, 12 out; about $0.0044 for this question" in out


def test_it_uses_the_answer_model_from_the_settings(command, capsys) -> None:
    ask_module.main(["--workspace", "w1", QUESTION])
    assert FakeLLM.settings_seen == [("gpt-6.1-terra", "none")]


def test_the_question_can_be_piped_in_instead_of_typed(command, capsys) -> None:
    command.setattr("sys.stdin", io.StringIO(QUESTION))
    assert ask_module.main(["--workspace", "w1"]) == 0
    assert capsys.readouterr().out.startswith("Revenue was $5.2 billion.")


def test_an_i_dont_know_answer_is_shown_with_its_passages(command, capsys) -> None:
    FakeLLM.text = ABSTAIN_REPLY
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert out.startswith(ABSTAIN_REPLY) and "WALMART_2019_10K" in out


def test_an_empty_question_is_refused(command, capsys) -> None:
    command.setattr("sys.stdin", io.StringIO("  \n"))
    assert ask_module.main(["--workspace", "w1"]) == 2
    assert "Give a question" in capsys.readouterr().out


def test_a_missing_openai_key_is_reported(command, capsys) -> None:
    no_key = Settings(_env_file=None, openai_api_key=None)
    command.setattr(ask_module, "get_settings", lambda: no_key)
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_a_workspace_with_no_documents_is_reported(command, capsys) -> None:
    assert ask_module.main(["--workspace", "empty-one", QUESTION]) == 2
    assert "No documents are stored in workspace 'empty-one'" in capsys.readouterr().out


def test_a_database_that_is_down_is_reported_without_its_message(command, capsys) -> None:
    dead = create_engine(
        "postgresql+psycopg://nobody:SECRETPW@127.0.0.1:1/none",
        connect_args={"connect_timeout": 1},
    )
    command.setattr(ask_module, "make_engine", lambda: dead)
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 2
    out = capsys.readouterr().out
    assert "cannot reach the database" in out and "SECRETPW" not in out


def test_a_failed_embedding_or_model_call_is_reported_without_secrets(command, capsys) -> None:
    FakeLLM.error = LLMError("model call failed: ApiError (status 500)")
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 1
    out = capsys.readouterr().out
    assert "model call failed: ApiError (status 500)" in out and "SECRET" not in out

    class BrokenEmbedder(FakeEmbedder):
        def embed_batch(self, texts):
            raise EmbeddingError("embedding request failed: RateLimitError (status 429)")

    command.setattr(ask_module, "OpenAIEmbedder", BrokenEmbedder)
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 1
    assert "status 429" in capsys.readouterr().out


def test_an_unexpected_error_shows_only_its_type(command, capsys) -> None:
    FakeLLM.error = RuntimeError("SECRET-DETAIL the prompt was SECRET QUESTION TEXT")
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 1
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "SECRET" not in out


def test_a_workspace_is_required_and_k_must_be_positive(command) -> None:
    with pytest.raises(SystemExit):
        ask_module.main([QUESTION])
    with pytest.raises(SystemExit):
        ask_module.main(["--workspace", "w1", "-k", "0", QUESTION])
