import json
from pathlib import Path

import pytest

from eval.datasets import load_datasets
from eval.judge_base import JudgeVerdict
from eval.metrics import summarize
from eval.run import evaluate, main
from eval.stub import OraclePipeline, StubPipeline
from src.common.types import Answer


@pytest.fixture(scope="module")
def questions():
    return load_datasets(["golden", "financebench"])


class FakeJudge:
    """Counts calls and always returns the same verdict. Never touches the network."""

    model = "fake-judge"

    def __init__(self, correct: bool = True) -> None:
        self.correct = correct
        self.calls = 0

    def grade(self, question: str, reference: str, answer: str) -> JudgeVerdict:
        self.calls += 1
        return JudgeVerdict(correct=self.correct, reason="fake")


class CrashingPipeline:
    name = "crashing"

    def answer(self, question: str) -> Answer:
        raise RuntimeError("SECRET-DETAIL-IN-MESSAGE")


def test_stub_pipeline_scores_zero_retrieval_and_abstains_everywhere(questions) -> None:
    summary = summarize(evaluate(StubPipeline(), questions, k=5))
    assert summary["n_questions"] == 197
    assert summary["recall_at_k"] == 0.0
    assert summary["mrr"] == 0.0
    assert summary["abstain_rate_on_unanswerable"] == 1.0
    assert summary["false_abstain_rate_on_answerable"] == 1.0
    assert summary["correct_rate_on_answerable"] is None


def test_oracle_pipeline_scores_perfectly(questions) -> None:
    summary = summarize(evaluate(OraclePipeline(questions), questions, k=5))
    assert summary["recall_at_k"] == 1.0
    assert summary["mrr"] == 1.0
    assert summary["abstain_rate_on_unanswerable"] == 1.0
    assert summary["false_abstain_rate_on_answerable"] == 0.0


def test_a_small_cutoff_lowers_oracle_recall_on_multi_page_questions(questions) -> None:
    summary = summarize(evaluate(OraclePipeline(questions), questions, k=1))
    assert summary["recall_at_k"] < 1.0
    assert summary["mrr"] == 1.0


def test_judge_is_never_called_when_it_is_off(questions) -> None:
    results = evaluate(OraclePipeline(questions), questions, k=5, judge=None)
    assert all(r.correct is None and not r.judged for r in results)


def test_judge_only_sees_answered_answerable_questions(questions) -> None:
    judge = FakeJudge(correct=True)
    summary = summarize(evaluate(OraclePipeline(questions), questions, k=5, judge=judge))
    assert judge.calls == 189  # 197 questions minus 8 unanswerable
    assert summary["correct_rate_on_answerable"] == 1.0
    assert summary["n_judge_calls"] == 189


def test_abstaining_on_answerable_questions_counts_wrong_without_a_judge_call(questions) -> None:
    judge = FakeJudge(correct=True)
    summary = summarize(evaluate(StubPipeline(), questions, k=5, judge=judge))
    assert judge.calls == 0
    assert summary["correct_rate_on_answerable"] == 0.0


def test_a_crashing_pipeline_is_recorded_not_fatal(questions) -> None:
    results = evaluate(CrashingPipeline(), questions[:5], k=5)
    assert all(r.error == "RuntimeError" for r in results)
    assert "SECRET-DETAIL-IN-MESSAGE" not in json.dumps([r.model_dump() for r in results])


def test_command_writes_a_score_file_and_prints_no_text(
    tmp_path: Path, questions, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--pipeline", "oracle", "--out-dir", str(tmp_path)]) == 0
    printed = capsys.readouterr().out

    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    report = json.loads(files[0].read_text(encoding="utf-8"))
    assert report["run"]["pipeline"] == "oracle"
    assert report["run"]["judge"] == {"enabled": False, "model": None}
    assert report["summary"]["recall_at_k"] == 1.0
    assert set(report["by_dataset"]) == {"golden", "financebench"}
    assert len(report["results"]) == 197

    # The console shows scores only: no question text, no answer text.
    assert "recall@5" in printed
    for q in questions[:20] + questions[-20:]:
        assert q.question not in printed
        if q.expected_answer:
            assert q.expected_answer not in printed


def test_command_can_run_on_one_dataset(tmp_path: Path) -> None:
    assert main(["--dataset", "golden", "--out-dir", str(tmp_path)]) == 0
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["summary"]["n_questions"] == 47
    assert report["run"]["pipeline"] == "stub"


def test_command_rejects_a_bad_cutoff(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["-k", "0", "--out-dir", str(tmp_path)])
