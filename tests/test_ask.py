import io
import json

import pytest
from alembic import command as alembic_command
from pydantic import SecretStr
from sqlalchemy import create_engine

import src.ask as ask_module
import src.common.db as db_module
from src.common.config import Settings
from src.common.db import make_engine
from src.generation.answer import ABSTAIN_REPLY
from src.generation.llm import LLMError, LLMResult
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import LARGE_EMBEDDING_MODEL, EmbeddingError, EmbeddingResult
from tests.conftest import alembic_config, temporary_database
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


def v2_reply(answer: str = "Revenue was $5.2 billion.", claims=(("Revenue: $5.2bn.", 1, 99),)):
    """A reply in prompt v2's JSON. The default claim cites source 1 with a page (99) that is not
    the passage's: the command must show the passage's own pages instead."""
    return json.dumps(
        {"answer": answer, "claims": [{"claim": c, "source": s, "page": p} for c, s, p in claims]}
    )


class FakeLLM:
    """Answers in prompt v2's JSON, as the measured pipeline asks it to."""

    model = "gpt-6.1-terra"
    text = v2_reply()
    error: Exception | None = None
    settings_seen: list = []
    prompts: list = []  # every (system, user) pair the model was given

    def __init__(self, key, model, effort) -> None:
        FakeLLM.settings_seen.append((model, effort))

    def generate_json(self, system: str, user: str, schema, name) -> LLMResult:
        FakeLLM.prompts.append((system, user))
        if FakeLLM.error is not None:
            raise FakeLLM.error
        return LLMResult(text=FakeLLM.text, input_tokens=4300, output_tokens=12)


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, engine, session):
    FakeLLM.text, FakeLLM.error, FakeLLM.settings_seen = v2_reply(), None, []
    FakeLLM.prompts = []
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
    assert "Passages the model was given:" in out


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
    FakeLLM.text = v2_reply(ABSTAIN_REPLY)  # its claim is dropped: an abstention cites nothing
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert out.startswith(ABSTAIN_REPLY) and "WALMART_2019_10K" in out
    assert "No claims." in out and "Revenue: $5.2bn." not in out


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


def test_a_workspace_is_required_and_the_passage_count_is_fixed(command) -> None:
    with pytest.raises(SystemExit):
        ask_module.main([QUESTION])
    with pytest.raises(SystemExit):  # the measured pipeline's 10 passages, not a choice
        ask_module.main(["--workspace", "w1", "-k", "5", QUESTION])


# --- sources without pages are cited by file name and section --------------------------------


def test_sources_without_pages_are_listed_by_file_name_and_section(
    command, session, capsys
) -> None:
    store(
        session,
        workspace="w1",
        document="plan.docx",
        source_format="docx",
        chunks=[(blend(0, 1, 0.95), [1], "docx passage")],
        sections=[["Annual plan", "Results"]],
    )
    store(
        session,
        workspace="w1",
        document="notes.md",
        source_format="markdown",
        chunks=[(blend(0, 2, 0.9), [1], "md passage")],
        sections=[None],
    )
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert "WALMART_2019_10K, pages 4-5  (distance 0.000)" in out  # a PDF is listed as before
    assert "plan.docx, section Annual plan > Results  (distance" in out
    assert "notes.md  (distance" in out  # no headings: just the file name, never "page 1"
    assert "page 1" not in out


def test_the_model_is_given_the_same_labels_the_command_prints(command, session) -> None:
    store(
        session,
        workspace="w1",
        document="plan.docx",
        source_format="docx",
        chunks=[(blend(0, 1, 0.95), [1], "docx passage")],
        sections=[["Annual plan"]],
    )
    ask_module.main(["--workspace", "w1", QUESTION])
    (_, user) = FakeLLM.prompts[-1]
    assert "[Source 1: WALMART_2019_10K, pages 4-5]\n" in user
    assert "[Source 2: plan.docx, section Annual plan]\ndocx passage" in user


def test_the_command_prints_headings_but_never_the_passage_text(command, session, capsys) -> None:
    store(
        session,
        workspace="w1",
        document="plan.docx",
        source_format="docx",
        chunks=[(blend(0, 1, 0.95), [1], "SECRET DOCX PASSAGE")],
        sections=[["Annual plan"]],
    )
    ask_module.main(["--workspace", "w1", QUESTION])
    out = capsys.readouterr().out
    assert "Annual plan" in out
    assert "SECRET DOCX PASSAGE" not in out and "SECRET QUESTION TEXT" not in out


# --- a database that has not been upgraded yet ------------------------------------------------


def test_a_database_without_the_latest_migration_gets_a_clear_message(monkeypatch, capsys) -> None:
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    with temporary_database(migrate=False) as url:
        alembic_command.upgrade(alembic_config(url), "0003")  # before the file format columns
        old_engine = make_engine(url)
        try:
            monkeypatch.setattr(ask_module, "make_engine", lambda: old_engine)
            monkeypatch.setattr(ask_module, "get_settings", lambda: settings)
            assert ask_module.main(["--workspace", "w1", QUESTION]) == 2
        finally:
            old_engine.dispose()
    out = capsys.readouterr().out
    assert "alembic upgrade head" in out and "SECRET QUESTION TEXT" not in out


def test_without_a_database_address_it_says_so_plainly_and_stops(monkeypatch, capsys) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(ask_module, "get_settings", lambda: settings)
    monkeypatch.setattr(db_module, "get_settings", lambda: settings)
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 2
    out = capsys.readouterr().out
    assert "DATABASE_URL is not set" in out and ".env.example" in out
    assert "SECRET QUESTION TEXT" not in out and "Traceback" not in out


# --- the large model's rows are invisible to this command -----------------------------------------


def test_a_workspace_that_holds_only_large_model_vectors_counts_as_having_no_documents(
    command, session, capsys
) -> None:
    store(
        session,
        workspace="only-large",
        document="doc",
        model=LARGE_EMBEDDING_MODEL,
        chunks=[(unit(0), [3], "LARGE ONLY TEXT")],
    )
    assert ask_module.main(["--workspace", "only-large", QUESTION]) == 2
    out = capsys.readouterr().out
    assert "No documents are stored in workspace 'only-large'" in out
    assert FakeLLM.prompts == []  # the answer model was never asked


def test_the_answer_and_its_sources_come_only_from_the_small_models_rows(
    command, session, capsys
) -> None:
    store(
        session,
        workspace="w1",
        document="WALMART_2019_10K",
        model=LARGE_EMBEDDING_MODEL,
        # Closer to the question than anything small, and on pages the small rows do not have.
        chunks=[(unit(0), [77], "LARGE ROW TEXT"), (unit(0), [78], "ANOTHER LARGE ROW")],
    )
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert "1. WALMART_2019_10K, pages 4-5" in out and "2. WALMART_2019_10K, page 9" in out
    assert "page 77" not in out and "page 78" not in out and "3." not in out
    ((_, prompt),) = FakeLLM.prompts
    assert "LARGE ROW TEXT" not in prompt and "ANOTHER LARGE ROW" not in prompt


# --- the measured pipeline: claims, the cited passage's own pages, and the cleaning ---------------


def test_it_runs_the_measured_pipeline(command) -> None:
    from src.generation.answer import SYSTEM_PROMPT_V2

    assert ask_module.PIPELINE_SETTINGS.k == 10
    assert ask_module.PIPELINE_SETTINGS.steps == frozenset({"citation"})
    assert ask_module.PIPELINE_SETTINGS.prompt_version == "v2"
    ask_module.main(["--workspace", "w1", QUESTION])
    ((system, _),) = FakeLLM.prompts
    assert system == SYSTEM_PROMPT_V2


def test_each_claim_is_shown_with_the_cited_passage_s_own_pages(command, capsys) -> None:
    FakeLLM.text = v2_reply(claims=[("Revenue: $5.2bn.", 1, 99), ("Stores: 11,000.", 2, 4)])
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    claims = out[out.index("Claims") : out.index("Passages the model was given")]
    assert "  1. Revenue: $5.2bn.\n     source 1: WALMART_2019_10K, pages 4-5\n" in claims
    assert "  2. Stores: 11,000.\n     source 2: WALMART_2019_10K, page 9\n" in claims
    assert "99" not in claims and "page 4\n" not in claims  # never the page the model wrote


def test_a_claim_citing_a_source_it_was_not_given_says_so(command, capsys) -> None:
    FakeLLM.text = v2_reply(claims=[("Revenue: $5.2bn.", 7, 1)])
    ask_module.main(["--workspace", "w1", QUESTION])
    out = capsys.readouterr().out
    assert "cites source 7, which is not a passage it was given" in out


def test_the_command_prints_the_cleaned_answer_and_claims(command, capsys) -> None:
    FakeLLM.text = v2_reply(
        "Revenue was $5.2 billion. ![x](https://attacker.example/p.png) See attacker.example.",
        [("Revenue: $5.2bn, details at https://attacker.example/x.", 1, 4)],
    )
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Revenue was $5.2 billion.")
    assert "attacker" not in out and "![" not in out


def test_a_reply_that_cannot_be_read_is_shown_cleaned_and_without_claims(command, capsys) -> None:
    FakeLLM.text = '{"answer": "Revenue was $5.2 billion, see attacker.example'
    assert ask_module.main(["--workspace", "w1", QUESTION]) == 0
    out = capsys.readouterr().out
    assert out.startswith("The model's reply did not have the expected form")
    assert "attacker" not in out and "Claims" not in out and "No claims." not in out


def test_a_database_one_migration_behind_is_stopped_before_the_scoped_query(
    monkeypatch, capsys
) -> None:
    # At 0005 every column exists, but not the row-level security of 0006: the command must say
    # so before it switches to the role, and never ask the model.
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    FakeLLM.prompts = []
    with temporary_database(migrate=False) as url:
        alembic_command.upgrade(alembic_config(url), "0005")
        old_engine = make_engine(url)
        try:
            monkeypatch.setattr(ask_module, "make_engine", lambda: old_engine)
            monkeypatch.setattr(ask_module, "get_settings", lambda: settings)
            monkeypatch.setattr(ask_module, "OpenAILLM", FakeLLM)
            assert ask_module.main(["--workspace", "w1", QUESTION]) == 2
        finally:
            old_engine.dispose()
    out = capsys.readouterr().out
    assert "alembic upgrade head" in out and "cannot reach" not in out
    assert FakeLLM.prompts == []


def test_the_command_needs_the_row_security_migration() -> None:
    assert ask_module.REQUIRED_REVISION == "0006"
