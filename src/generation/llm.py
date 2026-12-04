"""The model that writes answers, behind a small interface so it can be swapped.

The key stays wrapped until it is handed to the client. Error messages carry only the kind of
error and the HTTP status, never the server's message (which can echo request details).
"""

from dataclasses import dataclass
from typing import Any, Protocol

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

# Dollars per million tokens (input, output), from OpenAI's pricing page (2026-11-27). Discounts
# for cached input are ignored, so the cost shown is a slight overestimate.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5-nano": (0.05, 0.40),  # the checking model of row 11, as in the judge's price table
}
# A cap on the length of one answer, so a single reply can never run up a large bill.
MAX_ANSWER_TOKENS = 600


class LLMError(Exception):
    """The model call failed. The message never contains prompt text or keys."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int  # tokens of the prompt, as the provider counted them
    output_tokens: int


class LLM(Protocol):
    """Anything that can answer a prompt. Tests use a fake."""

    model: str

    def generate(self, system: str, user: str) -> LLMResult: ...


class StructuredLLM(LLM, Protocol):
    """A model that can also answer in a given JSON schema (row 10 onward)."""

    def generate_json(
        self, system: str, user: str, schema: dict[str, Any], name: str
    ) -> LLMResult: ...


def llm_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated dollars for one call, or None if the model's price is not known."""
    prices = PRICES_PER_MILLION.get(model)
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000


def _text_of(content: Any) -> str:
    """The text of a reply, whether it comes back as one string or as a list of parts."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "".join(parts)


class OpenAILLM:
    """Answers with an OpenAI chat model. No tools are given to the model."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gpt-6.1-terra",
        reasoning_effort: str | None = "none",
        max_retries: int = 3,
    ) -> None:
        """``max_retries`` is how often the client itself retries a failed call. Row 10 onward
        uses 0: a failed call then stops the run instead of being sent again."""
        self.model = model
        self._client = ChatOpenAI(
            model=model,
            api_key=api_key,
            reasoning_effort=reasoning_effort or None,
            max_tokens=MAX_ANSWER_TOKENS,
            max_retries=max_retries,
            request_timeout=120,
        )

    def generate(self, system: str, user: str) -> LLMResult:
        return self._call(self._client, system, user)

    def generate_json(self, system: str, user: str, schema: dict[str, Any], name: str) -> LLMResult:
        """Like ``generate``, but the reply must follow ``schema`` (OpenAI structured output,
        strict mode). The reply's text is returned as it is; reading it is the caller's job, so
        a reply that does not fit is never lost."""
        bound = self._client.bind(
            response_format={
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            }
        )
        return self._call(bound, system, user)

    @staticmethod
    def _call(client: Any, system: str, user: str) -> LLMResult:
        try:
            message = client.invoke([("system", system), ("user", user)])
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            suffix = f" (status {status})" if status else ""
            raise LLMError(f"model call failed: {type(exc).__name__}{suffix}") from None
        usage = getattr(message, "usage_metadata", None) or {}
        return LLMResult(
            text=_text_of(message.content).strip(),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )
