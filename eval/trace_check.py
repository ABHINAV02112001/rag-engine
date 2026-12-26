"""Make one traced judge call to confirm LangSmith tracing works.

Run: ``uv run python -m eval.trace_check``

A standalone check. It reproduces no published result, and the app does not use it or trace.

What it sends to LangSmith: the judge's grading instructions, an INVENTED question and answers
(see below), the model name, token counts, timing and the verdict. It never sends golden-set or
filing text, and never anything from .env. It prints only status information, never prompt or
answer text and never a key.

It spends one tiny OpenAI call (well under a tenth of a cent) and uploads one trace.
"""

import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

from langsmith.run_helpers import get_current_run_tree, traceable

from eval.judge import JudgeError, make_openai_judge
from src.common.config import Settings, get_settings
from src.common.tracing import TracingError, make_client, trace_context

# Invented on purpose. Never replace these with real questions or document text.
QUESTION = "What was the company's total revenue in 2022?"
REFERENCE = "Total revenue in 2022 was $5.2 billion."
ANSWER = "The company reported 2022 total revenue of about $5.2 billion."


def _seconds(run: Any) -> str:
    start, end = getattr(run, "start_time", None), getattr(run, "end_time", None)
    return f"{(end - start).total_seconds():.1f}s" if start and end else "unknown"


def run_check(
    settings: Settings,
    *,
    make_judge: Callable[..., Any] = make_openai_judge,
    client_factory: Callable[[Settings], Any] = make_client,
    attempts: int = 10,
    delay: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Exit code: 0 trace sent and read back, 1 could not be confirmed, 2 setup failed."""
    if not settings.langsmith_tracing:
        print("tracing is off: set LANGSMITH_TRACING=true in .env and try again")
        return 2
    if settings.langsmith_api_key is None:
        print("LANGSMITH_API_KEY is not set in .env")
        return 2
    try:
        judge = make_judge(
            settings.judge_model, settings.judge_reasoning_effort, settings.openai_api_key
        )
        client = client_factory(settings)
    except (JudgeError, TracingError) as exc:
        print(f"setup error: {exc}")
        return 2

    print(f"project: {settings.langsmith_project}")
    print(f"server: {'custom endpoint' if settings.langsmith_endpoint else 'default (US)'}")
    print(f"judge model: {settings.judge_model}")

    captured: dict[str, Any] = {}

    @traceable(name="tracing_check", run_type="chain", client=client)
    def tracing_check() -> bool:
        tree = get_current_run_tree()
        captured["run_id"] = str(tree.id) if tree is not None else None
        return judge.grade(QUESTION, REFERENCE, ANSWER).correct

    try:
        with trace_context(
            settings,
            tags=["tracing-check"],
            metadata={"purpose": "tracing check"},
            client=client,
        ):
            correct = tracing_check()
    except JudgeError as exc:
        print(f"judge error: {exc}")
        return 2
    print(f"verdict on the invented example: correct={correct} (expected True)")

    try:
        client.flush()  # wait for the background upload to finish
    except Exception as exc:  # type only: messages can echo request details
        print(f"upload problem: {type(exc).__name__}")
        return 1

    run_id = captured.get("run_id")
    if run_id is None:
        print("no run id was captured, so the trace cannot be confirmed here; check the website")
        return 1

    # read_run is marked deprecated in this library version (removal planned after 2027-01-31).
    # Kept only for this diagnostic. Replace it with Client.runs.retrieve when that is needed.
    run = None
    for _ in range(attempts):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                run = client.read_run(run_id)
            break
        except Exception:  # the trace may not be readable yet; wait and retry
            sleep(delay)
    if run is None:
        print(f"trace {run_id} was sent but could not be read back; check the LangSmith website")
        return 1

    print("trace confirmed in LangSmith")
    print(f"  run id: {run_id}")
    print(f"  name: {run.name}   status: {run.status}   time: {_seconds(run)}")
    print(
        f"  tokens: total={getattr(run, 'total_tokens', None)} "
        f"prompt={getattr(run, 'prompt_tokens', None)} "
        f"completion={getattr(run, 'completion_tokens', None)}"
    )
    print(f"  open the project '{settings.langsmith_project}' on the LangSmith website to see it")
    return 0


def main() -> int:
    return run_check(get_settings())


if __name__ == "__main__":
    sys.exit(main())
