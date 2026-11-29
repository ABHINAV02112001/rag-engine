import json
from pathlib import Path

import pytest

from eval.datasets import load_datasets
from eval.judge_base import JudgeVerdict
from eval.metrics import summarize
from eval.run import evaluate, main
from eval.stub import OraclePipeline, StubPipeline
from src.common.types import Answer, RetrievedChunk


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


# --- faithfulness, latency and cost ---------------------------------------------------------


class FaithJudge(FakeJudge):
    """Also answers faithfulness checks, and records what it was asked."""

    def __init__(self, supported: bool = True) -> None:
        super().__init__()
        self.supported = supported
        self.faithfulness_calls: list[tuple[list[str], str]] = []

    def check_faithfulness(self, passages, answer) -> JudgeVerdict:
        self.faithfulness_calls.append((list(passages), answer))
        return JudgeVerdict(correct=self.supported, reason="because")


class PassagePipeline:
    """Answers every question from two fixed passages, and reports what it spent."""

    name = "passages"

    def __init__(self, *, abstain: bool = False, with_text: bool = True) -> None:
        self.abstain, self.with_text, self.spent = abstain, with_text, 0.0

    def answer(self, question: str) -> Answer:
        self.spent += 0.004
        chunks = [
            RetrievedChunk(
                document="d",
                pages=[i],
                rank=i,
                chunk_id=i,
                text=f"passage {i}" if self.with_text else None,
            )
            for i in (1, 2)
        ]
        return Answer(text="The answer is 42.", abstained=self.abstain, chunks=chunks)

    def cost_so_far(self) -> float:
        return self.spent


def test_every_answer_with_passages_gets_a_faithfulness_check(questions) -> None:
    judge = FaithJudge(supported=True)
    results = evaluate(PassagePipeline(), questions[:6], k=5, judge=judge)
    assert [r.faithful for r in results] == [True] * 6
    assert all(r.faithfulness_reason == "because" for r in results)
    assert judge.faithfulness_calls[0] == (["passage 1", "passage 2"], "The answer is 42.")
    assert len(judge.faithfulness_calls) == 6


def test_an_unsupported_answer_is_recorded_as_unfaithful(questions) -> None:
    results = evaluate(PassagePipeline(), questions[:3], k=5, judge=FaithJudge(supported=False))
    assert [r.faithful for r in results] == [False, False, False]
    assert summarize(results)["faithfulness_rate"] == 0.0


def test_abstentions_make_no_claims_so_they_are_not_checked(questions) -> None:
    judge = FaithJudge()
    results = evaluate(PassagePipeline(abstain=True), questions[:4], k=5, judge=judge)
    assert all(r.faithful is None for r in results) and judge.faithfulness_calls == []


def test_answers_without_passage_text_are_not_checked(questions) -> None:
    judge = FaithJudge()
    results = evaluate(OraclePipeline(questions), questions[:5], k=5, judge=judge)
    assert all(r.faithful is None for r in results) and judge.faithfulness_calls == []


def test_nothing_is_checked_when_the_judge_is_off(questions) -> None:
    results = evaluate(PassagePipeline(), questions[:3], k=5, judge=None)
    assert all(r.faithful is None for r in results)


def test_an_unanswerable_question_that_gets_an_answer_is_checked_too(questions) -> None:
    unanswerable = [q for q in questions if q.is_unanswerable][:2]
    judge = FaithJudge()
    results = evaluate(PassagePipeline(), unanswerable, k=5, judge=judge)
    assert [r.faithful for r in results] == [True, True] and len(judge.faithfulness_calls) == 2


def test_latency_and_cost_are_recorded_for_a_pipeline_that_reports_its_spend(questions) -> None:
    results = evaluate(PassagePipeline(), questions[:5], k=5)
    assert all(r.latency_seconds is not None and r.latency_seconds >= 0 for r in results)
    assert [r.cost_usd for r in results] == pytest.approx([0.004] * 5)
    assert summarize(results)["total_cost_usd"] == pytest.approx(0.02)


def test_a_pipeline_that_does_not_report_spend_has_latency_but_no_cost(questions) -> None:
    results = evaluate(StubPipeline(), questions[:3], k=5)
    assert all(r.cost_usd is None and r.latency_seconds is not None for r in results)


def test_passage_text_never_reaches_the_saved_results(questions) -> None:
    results = evaluate(PassagePipeline(), questions[:3], k=5, judge=FaithJudge())
    saved = json.dumps([r.model_dump() for r in results])
    assert "passage 1" not in saved and "passage 2" not in saved
    assert '"chunk_id": 1' in saved  # the id is kept, so an answer can be reloaded later


def test_command_can_run_on_one_dataset(tmp_path: Path) -> None:
    assert main(["--dataset", "golden", "--out-dir", str(tmp_path)]) == 0
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["summary"]["n_questions"] == 47
    assert report["run"]["pipeline"] == "stub"


def test_command_rejects_a_bad_cutoff(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["-k", "0", "--out-dir", str(tmp_path)])
