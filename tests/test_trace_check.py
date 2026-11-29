import contextlib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

import eval.trace_check as trace_check
from eval.judge import JudgeError
from eval.judge_base import JudgeVerdict
from eval.trace_check import ANSWER, QUESTION, REFERENCE, run_check
from src.common.config import Settings

LANGSMITH_KEY = "ls-test-not-a-real-key"
OPENAI_KEY = "sk-test-not-a-real-key"


def make_settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "langsmith_tracing": True,
        "langsmith_api_key": SecretStr(LANGSMITH_KEY),
        "openai_api_key": SecretStr(OPENAI_KEY),
        "langsmith_project": "rag-engine",
        "langsmith_endpoint": None,
        "judge_model": "gpt-6-luna",
        "judge_reasoning_effort": "none",
    }
    values.update(overrides)
    return Settings(**values)


class FakeJudge:
    model = "gpt-6-luna"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def grade(self, question: str, reference: str, answer: str) -> JudgeVerdict:
        self.calls.append((question, reference, answer))
        return JudgeVerdict(correct=True, reason="fake")


class FakeClient:
    """Pretends to be LangSmith. read_run fails ``failures`` times, then succeeds."""

    def __init__(self, failures: int = 0, flush_error: Exception | None = None) -> None:
        self.failures, self.flush_error = failures, flush_error
        self.flushed = 0
        self.read_ids: list[str] = []

    def flush(self) -> None:
        self.flushed += 1
        if self.flush_error is not None:
            raise self.flush_error

    def read_run(self, run_id: str):
        self.read_ids.append(run_id)
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("SECRET-DETAIL not found yet")
        start = datetime(2026, 1, 1, tzinfo=UTC)
        return SimpleNamespace(
            name="tracing_check",
            status="success",
            start_time=start,
            end_time=start + timedelta(seconds=1.5),
            total_tokens=330,
            prompt_tokens=300,
            completion_tokens=30,
        )


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch):
    """Replace the real tracing machinery with recorders. Returns what was recorded."""
    seen: dict = {"contexts": []}

    def fake_trace_context(settings, **kwargs):
        seen["contexts"].append(kwargs)
        return contextlib.nullcontext()

    monkeypatch.setattr(trace_check, "trace_context", fake_trace_context)
    monkeypatch.setattr(trace_check, "traceable", lambda **kwargs: lambda func: func)
    monkeypatch.setattr(trace_check, "get_current_run_tree", lambda: SimpleNamespace(id="run-123"))
    return seen


def run(settings: Settings, judge=None, client=None, **kwargs) -> int:
    judge = judge or FakeJudge()
    client = client or FakeClient()
    return run_check(
        settings,
        make_judge=lambda model, effort, key: judge,
        client_factory=lambda s: client,
        sleep=lambda seconds: None,
        **kwargs,
    )


def test_a_successful_check_sends_one_invented_call_and_confirms_it(traced, capsys) -> None:
    judge, client = FakeJudge(), FakeClient()
    assert run(make_settings(), judge, client) == 0
    printed = capsys.readouterr().out

    assert judge.calls == [(QUESTION, REFERENCE, ANSWER)]  # exactly one call, on invented text
    assert client.flushed == 1
    assert client.read_ids == ["run-123"]
    assert "trace confirmed" in printed
    assert "tokens: total=330" in printed
    assert traced["contexts"][0]["tags"] == ["tracing-check"]
    assert traced["contexts"][0]["client"] is client


def test_the_output_has_no_prompt_text_and_no_keys(traced, capsys) -> None:
    run(make_settings())
    printed = capsys.readouterr().out
    for secret in (QUESTION, REFERENCE, ANSWER, LANGSMITH_KEY, OPENAI_KEY):
        assert secret not in printed


def test_nothing_runs_when_tracing_is_switched_off(traced, capsys) -> None:
    judge = FakeJudge()
    assert run(make_settings(langsmith_tracing=False), judge) == 2
    assert judge.calls == []
    assert "tracing is off" in capsys.readouterr().out


def test_nothing_runs_without_a_langsmith_key(traced, capsys) -> None:
    judge = FakeJudge()
    assert run(make_settings(langsmith_api_key=None), judge) == 2
    assert judge.calls == []
    assert "LANGSMITH_API_KEY" in capsys.readouterr().out


def test_a_missing_openai_key_stops_the_check(traced, capsys) -> None:
    def no_key(model, effort, key):
        raise JudgeError("OPENAI_API_KEY is not set in .env")

    code = run_check(make_settings(), make_judge=no_key, client_factory=lambda s: FakeClient())
    assert code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_a_slow_trace_is_retried_until_it_can_be_read(traced) -> None:
    client = FakeClient(failures=2)
    assert run(make_settings(), client=client) == 0
    assert len(client.read_ids) == 3


def test_a_trace_that_never_appears_is_reported_not_hidden(traced, capsys) -> None:
    client = FakeClient(failures=99)
    assert run(make_settings(), client=client, attempts=3) == 1
    printed = capsys.readouterr().out
    assert "could not be read back" in printed
    assert "SECRET-DETAIL" not in printed  # error messages are never printed


def test_an_upload_problem_shows_only_the_error_type(traced, capsys) -> None:
    client = FakeClient(flush_error=ConnectionError("SECRET-DETAIL token ls-abc"))
    assert run(make_settings(), client=client) == 1
    printed = capsys.readouterr().out
    assert "ConnectionError" in printed
    assert "SECRET-DETAIL" not in printed


def test_a_judge_failure_during_the_call_is_reported(traced, capsys) -> None:
    class BrokenJudge(FakeJudge):
        def grade(self, question, reference, answer):
            raise JudgeError("model call failed: ApiError (status 500)")

    assert run(make_settings(), judge=BrokenJudge()) == 2
    assert "model call failed" in capsys.readouterr().out


def test_the_invented_example_is_not_taken_from_the_datasets() -> None:
    from eval.datasets import load_datasets

    real_text = {q.question for q in load_datasets(["golden", "financebench"])}
    real_text |= {q.expected_answer for q in load_datasets(["golden", "financebench"])}
    assert QUESTION not in real_text and REFERENCE not in real_text and ANSWER not in real_text
