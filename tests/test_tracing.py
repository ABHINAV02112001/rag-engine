import contextlib
import inspect

import pytest
from langsmith import Client
from langsmith.run_helpers import tracing_context
from pydantic import SecretStr

import src.common.tracing as tracing
from src.common.config import Settings
from src.common.tracing import TracingError, make_client, trace_context, tracing_requested

FAKE_KEY = "ls-test-not-a-real-key"


def make_settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "langsmith_tracing": True,
        "langsmith_api_key": SecretStr(FAKE_KEY),
        "langsmith_project": "rag-engine",
        "langsmith_endpoint": None,
    }
    values.update(overrides)
    return Settings(**values)


class RecordingClient:
    """Stands in for langsmith.Client. Records how it was built. No network."""

    built: list[dict] = []

    def __init__(self, **kwargs) -> None:
        RecordingClient.built.append(kwargs)


@pytest.fixture
def recorders(monkeypatch: pytest.MonkeyPatch):
    RecordingClient.built = []
    contexts: list[dict] = []

    def fake_tracing_context(**kwargs):
        contexts.append(kwargs)
        return contextlib.nullcontext()

    monkeypatch.setattr(tracing, "Client", RecordingClient)
    monkeypatch.setattr(tracing, "tracing_context", fake_tracing_context)
    return contexts


# --- when tracing is on or off ------------------------------------------------------------


def test_tracing_is_requested_only_with_the_flag_and_a_key() -> None:
    assert tracing_requested(make_settings())
    assert not tracing_requested(make_settings(langsmith_tracing=False))
    assert not tracing_requested(make_settings(langsmith_api_key=None))


def test_tracing_is_explicitly_turned_off_when_the_flag_is_off(recorders) -> None:
    trace_context(make_settings(langsmith_tracing=False))
    assert recorders == [{"enabled": False}]
    assert RecordingClient.built == []  # no client, so nothing can be uploaded


def test_tracing_is_turned_off_when_the_key_is_missing(recorders) -> None:
    trace_context(make_settings(langsmith_api_key=None))
    assert recorders == [{"enabled": False}]
    assert RecordingClient.built == []


def test_tracing_is_turned_on_with_the_project_tags_and_metadata(recorders) -> None:
    trace_context(make_settings(), tags=["check"], metadata={"purpose": "test"})
    (context,) = recorders
    assert context["enabled"] is True
    assert context["project_name"] == "rag-engine"
    assert context["tags"] == ["check"]
    assert context["metadata"] == {"purpose": "test"}
    assert isinstance(context["client"], RecordingClient)


def test_a_client_passed_in_is_used_and_no_second_one_is_built(recorders) -> None:
    mine = RecordingClient()
    RecordingClient.built = []
    trace_context(make_settings(), client=mine)
    assert recorders[0]["client"] is mine
    assert RecordingClient.built == []


# --- the client ---------------------------------------------------------------------------


def test_client_gets_the_key_as_plain_text_only_at_the_last_moment(recorders) -> None:
    make_client(make_settings())
    (kwargs,) = RecordingClient.built
    assert kwargs["api_key"] == FAKE_KEY
    assert kwargs["api_url"] is None  # the default (US) server
    assert kwargs["hide_inputs"] is False and kwargs["hide_outputs"] is False


def test_a_custom_endpoint_is_passed_through(recorders) -> None:
    make_client(make_settings(langsmith_endpoint="https://eu.example.test"))
    assert RecordingClient.built[0]["api_url"] == "https://eu.example.test"


def test_inputs_and_outputs_can_be_hidden(recorders) -> None:
    trace_context(make_settings(), hide_inputs=True, hide_outputs=True)
    kwargs = RecordingClient.built[0]
    assert kwargs["hide_inputs"] is True and kwargs["hide_outputs"] is True


def test_making_a_client_without_a_key_is_a_clear_error(recorders) -> None:
    with pytest.raises(TracingError, match="LANGSMITH_API_KEY"):
        make_client(make_settings(langsmith_api_key=None))
    assert RecordingClient.built == []


def test_the_key_does_not_appear_in_the_settings_text() -> None:
    assert FAKE_KEY not in repr(make_settings())


# --- the real library still has the parameters we use -------------------------------------


def test_the_real_library_accepts_the_arguments_we_pass() -> None:
    context_params = set(inspect.signature(tracing_context).parameters)
    assert {"enabled", "client", "project_name", "tags", "metadata"} <= context_params
    client_params = set(inspect.signature(Client.__init__).parameters)
    assert {"api_url", "api_key", "hide_inputs", "hide_outputs"} <= client_params


def test_the_real_disabled_context_works_as_a_context_manager() -> None:
    with trace_context(make_settings(langsmith_tracing=False)):
        pass
