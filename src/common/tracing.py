"""LangSmith tracing, switched on explicitly and only around the code that asks for it.

Kept only for eval/trace_check.py, which makes one traced call. It reproduces no published result,
and the app does not use it: neither the app nor any evaluation run is traced.

A trace uploads prompts and answers to LangSmith's servers, so nothing here switches tracing on
by itself. The library reads tracing switches from operating-system environment variables, and
our ``Settings`` class does not export ``.env`` values to the environment, so ``LANGSMITH_TRACING``
in ``.env`` alone does nothing. Code must opt in with ``trace_context(settings)``.

Rules followed here:
  * Tracing is off unless LANGSMITH_TRACING is true AND a key is set.
  * When it is off, ``trace_context`` explicitly turns tracing off, even if the environment
    tried to turn it on.
  * The API key stays wrapped as a SecretStr until the moment it is given to the client.
  * Nothing here prints anything.
"""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Any

from langsmith import Client
from langsmith.run_helpers import tracing_context

from src.common.config import Settings


class TracingError(Exception):
    """Tracing cannot be set up. The message never contains a key."""


def tracing_requested(settings: Settings) -> bool:
    """True only if tracing is switched on in the settings and a key exists."""
    return settings.langsmith_tracing and settings.langsmith_api_key is not None


def make_client(
    settings: Settings, *, hide_inputs: bool = False, hide_outputs: bool = False
) -> Client:
    """Build the LangSmith client. ``hide_*`` keeps prompts or answers out of the trace."""
    key = settings.langsmith_api_key
    if key is None:
        raise TracingError("LANGSMITH_API_KEY is not set in .env")
    return Client(
        api_url=settings.langsmith_endpoint or None,
        api_key=key.get_secret_value(),
        hide_inputs=hide_inputs,
        hide_outputs=hide_outputs,
    )


def trace_context(
    settings: Settings,
    *,
    tags: Sequence[str] | None = None,
    metadata: dict[str, Any] | None = None,
    hide_inputs: bool = False,
    hide_outputs: bool = False,
    client: Client | None = None,
) -> AbstractContextManager[None]:
    """Use as ``with trace_context(settings): ...``. Calls inside it are traced if enabled."""
    if not tracing_requested(settings):
        return tracing_context(enabled=False)
    return tracing_context(
        enabled=True,
        client=client or make_client(settings, hide_inputs=hide_inputs, hide_outputs=hide_outputs),
        project_name=settings.langsmith_project,
        tags=list(tags) if tags else None,
        metadata=metadata,
    )
