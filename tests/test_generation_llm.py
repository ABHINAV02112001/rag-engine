from types import SimpleNamespace

import pytest
from pydantic import SecretStr

import src.generation.llm as llm_module
from src.generation.llm import (
    MAX_ANSWER_TOKENS,
    LLMError,
    LLMResult,
    OpenAILLM,
    llm_cost_usd,
)

KEY = "sk-test-not-a-real-key"


class FakeChat:
    """Stands in for ChatOpenAI. Records how it is built and used. No network."""

    created: list[dict] = []
    sent: list = []
    reply = None
    error: Exception | None = None

    def __init__(self, **kwargs) -> None:
        FakeChat.created.append(kwargs)

    bound: list[dict] = []

    def invoke(self, messages):
        FakeChat.sent.append(messages)
        if FakeChat.error is not None:
            raise FakeChat.error
        return FakeChat.reply

    def bind(self, **kwargs):
        FakeChat.bound.append(kwargs)
        return self


def reply(content, usage=None):
    return SimpleNamespace(content=content, usage_metadata=usage)


@pytest.fixture
def fake_chat(monkeypatch: pytest.MonkeyPatch):
    FakeChat.created, FakeChat.sent, FakeChat.bound = [], [], []
    FakeChat.reply, FakeChat.error = reply("ok"), None
    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeChat)
    return FakeChat


# --- cost -----------------------------------------------------------------------------------


def test_cost_of_one_million_tokens_each_way() -> None:
    assert llm_cost_usd("gpt-6.1-terra", 1_000_000, 1_000_000) == pytest.approx(6.0)
    assert llm_cost_usd("gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.6)


def test_cost_of_a_typical_question() -> None:
    # 4,300 tokens in at $1 per million and 100 out at $5 per million.
    assert llm_cost_usd("gpt-6.1-terra", 4_300, 100) == pytest.approx(0.0043 + 0.0005)


def test_an_unknown_model_has_no_cost() -> None:
    assert llm_cost_usd("some-future-model", 100, 100) is None


# --- the wrapper ----------------------------------------------------------------------------


def test_the_client_is_built_with_the_agreed_settings(fake_chat) -> None:
    OpenAILLM(SecretStr(KEY), "gpt-6.1-terra", "none")
    (kwargs,) = fake_chat.created
    assert kwargs["model"] == "gpt-6.1-terra"
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["max_tokens"] == MAX_ANSWER_TOKENS == 600
    assert isinstance(kwargs["api_key"], SecretStr)  # handed over still wrapped
    assert kwargs["api_key"].get_secret_value() == KEY


def test_no_reasoning_effort_is_passed_as_none(fake_chat) -> None:
    OpenAILLM(SecretStr(KEY), "m", None)
    OpenAILLM(SecretStr(KEY), "m", "")
    assert [c["reasoning_effort"] for c in fake_chat.created] == [None, None]


def test_generate_sends_system_and_user_messages_and_reads_the_usage(fake_chat) -> None:
    fake_chat.reply = reply(
        "  Revenue was $5.2 billion.\n", {"input_tokens": 4310, "output_tokens": 9}
    )
    result = OpenAILLM(SecretStr(KEY)).generate("SYSTEM", "USER")
    assert fake_chat.sent == [[("system", "SYSTEM"), ("user", "USER")]]
    assert result == LLMResult(text="Revenue was $5.2 billion.", input_tokens=4310, output_tokens=9)


def test_a_reply_made_of_parts_is_joined(fake_chat) -> None:
    fake_chat.reply = reply([{"type": "text", "text": "Hello "}, "world", {"type": "image"}])
    assert OpenAILLM(SecretStr(KEY)).generate("s", "u").text == "Hello world"


def test_missing_usage_counts_as_zero(fake_chat) -> None:
    fake_chat.reply = reply("ok", None)
    result = OpenAILLM(SecretStr(KEY)).generate("s", "u")
    assert (result.input_tokens, result.output_tokens) == (0, 0)


def test_a_failed_call_shows_only_the_error_type_and_status(fake_chat) -> None:
    class RateLimited(Exception):
        status_code = 429

    fake_chat.error = RateLimited(f"bad key {KEY}; prompt was SECRET PROMPT")
    with pytest.raises(LLMError) as info:
        OpenAILLM(SecretStr(KEY)).generate("SECRET PROMPT", "u")
    message = str(info.value)
    assert "RateLimited" in message and "429" in message
    assert KEY not in message and "SECRET PROMPT" not in message


def test_the_key_does_not_appear_in_the_object_text(fake_chat) -> None:
    llm = OpenAILLM(SecretStr(KEY))
    assert KEY not in repr(llm) and KEY not in str(vars(llm).get("model"))


# --- structured output (row 10) -------------------------------------------------------------


def test_generate_json_asks_for_the_schema_in_strict_mode(fake_chat) -> None:
    schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    fake_chat.reply = reply(
        '{"answer": "x", "claims": []}', {"input_tokens": 40, "output_tokens": 9}
    )
    llm = OpenAILLM(SecretStr(KEY))
    result = llm.generate_json("system text", "user text", schema, "cited_answer")
    assert fake_chat.bound == [
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "cited_answer", "strict": True, "schema": schema},
            }
        }
    ]
    assert fake_chat.sent[-1] == [("system", "system text"), ("user", "user text")]
    assert result == LLMResult(
        text='{"answer": "x", "claims": []}', input_tokens=40, output_tokens=9
    )
    assert fake_chat.created[-1]["max_tokens"] == MAX_ANSWER_TOKENS  # the 600-token limit stays


def test_generate_json_hides_the_error_message_too(fake_chat) -> None:
    fake_chat.error = RuntimeError(f"server said: {KEY} and the prompt text")
    with pytest.raises(LLMError) as caught:
        OpenAILLM(SecretStr(KEY)).generate_json("s", "u", {}, "cited_answer")
    assert KEY not in str(caught.value) and "prompt text" not in str(caught.value)


def test_plain_generate_sends_no_response_format(fake_chat) -> None:
    OpenAILLM(SecretStr(KEY)).generate("s", "u")
    assert fake_chat.bound == []


def test_retries_are_three_by_default_and_can_be_turned_off(fake_chat) -> None:
    OpenAILLM(SecretStr(KEY))
    assert fake_chat.created[-1]["max_retries"] == 3  # row 1 and the naive pipeline: unchanged
    OpenAILLM(SecretStr(KEY), max_retries=0)
    assert fake_chat.created[-1]["max_retries"] == 0  # row 10 onward: never sent twice


# --- no model is ever given tools ---------------------------------------------------------------

TOOL_FIELDS = {"tools", "tool_choice", "functions", "function_call", "parallel_tool_calls"}


class _Intercepted(Exception):
    """Raised in place of sending: the request is recorded and never leaves the machine."""


@pytest.fixture
def requests_sent(monkeypatch):
    """Every request the OpenAI client would send, captured before it is sent.

    The client sends through its own HTTP library (the base class of openai.DefaultHttpxClient),
    so that class's ``send`` is replaced. As a second guard the base URL points at a closed local
    port: if the interception ever stopped working, nothing would reach OpenAI."""
    import json

    import openai

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
    client_class = next(
        c
        for c in openai.DefaultHttpxClient.__mro__
        if c.__name__ == "Client" and c.__module__.split(".")[0].startswith("httpx")
    )
    sent: list[tuple[str, dict]] = []

    def send(self, request, **kwargs):
        sent.append((request.url.path, json.loads(request.content or b"{}")))
        raise _Intercepted()

    monkeypatch.setattr(client_class, "send", send)
    return sent


def test_the_answer_model_the_judge_and_the_classifier_are_given_no_tools(requests_sent):
    from eval.judge import JudgeError, make_openai_invoke
    from src.common.config import Settings
    from src.ingestion.scan import ClassifierError, make_openai_classifier

    key = SecretStr("sk-test-not-a-real-key")
    settings = Settings(_env_file=None)
    schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    answer = OpenAILLM(key, settings.answer_model, settings.answer_reasoning_effort, max_retries=0)
    judge = make_openai_invoke(
        settings.judge_model, settings.judge_reasoning_effort, key, max_retries=0
    )
    classify = make_openai_classifier(key, max_retries=0)
    calls = [
        (LLMError, lambda: answer.generate("system", "user")),
        (LLMError, lambda: answer.generate_json("system", "user", schema, "cited_answer")),
        (JudgeError, lambda: judge("system", "user")),
        (ClassifierError, lambda: classify("text")),
    ]
    for error, call in calls:
        with pytest.raises(error):
            call()
    assert len(requests_sent) == 4  # one request each, and none of them was sent
    for path, body in requests_sent:
        assert path.endswith("/chat/completions")
        assert not TOOL_FIELDS & set(body), sorted(body)  # no tools, and no function calling
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
    # The three structured replies are asked for as a JSON schema, never through a tool call.
    assert ["response_format" in body for _, body in requests_sent] == [False, True, True, True]
