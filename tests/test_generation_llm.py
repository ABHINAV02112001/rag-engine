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

    def invoke(self, messages):
        FakeChat.sent.append(messages)
        if FakeChat.error is not None:
            raise FakeChat.error
        return FakeChat.reply


def reply(content, usage=None):
    return SimpleNamespace(content=content, usage_metadata=usage)


@pytest.fixture
def fake_chat(monkeypatch: pytest.MonkeyPatch):
    FakeChat.created, FakeChat.sent = [], []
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
