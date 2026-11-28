"""Run the evaluation: ``uv run python -m eval.run``.

Sends every question to a pipeline, scores the results and writes a score file to
eval/results/ (git-ignored). The console shows only counts and scores. It never prints
question or answer text.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.datasets import DATASET_FILES, EvalQuestion, load_datasets
from eval.judge_base import Judge
from eval.metrics import (
    QuestionResult,
    recall_at_k,
    reciprocal_rank,
    summarize,
    summarize_by,
)
from eval.stub import OraclePipeline, StubPipeline
from src.common.interfaces import Pipeline
from src.common.types import Answer

RESULTS_DIR = Path(__file__).parent / "results"
PIPELINES = ["stub", "oracle"]


def build_pipeline(name: str, questions: list[EvalQuestion]) -> Pipeline:
    if name == "stub":
        return StubPipeline()
    if name == "oracle":
        return OraclePipeline(questions)
    raise ValueError(f"unknown pipeline {name!r}; choose from {PIPELINES}")


def evaluate(
    pipeline: Pipeline,
    questions: list[EvalQuestion],
    k: int,
    judge: Judge | None = None,
) -> list[QuestionResult]:
    """Ask every question and score the answers. A crash on one question is recorded, not fatal."""
    results = []
    for q in questions:
        error = None
        try:
            answer = pipeline.answer(q.question)
        except Exception as exc:  # record the type only, never the message
            error = type(exc).__name__
            answer = Answer(text="", abstained=False, chunks=[])

        recall = rr = None
        if not q.is_unanswerable:
            recall = recall_at_k(q.document, q.pages, answer.chunks, k)
            rr = reciprocal_rank(q.document, q.pages, answer.chunks, k)

        judged, correct, reason = False, None, None
        if judge is not None and not q.is_unanswerable and q.expected_answer is not None:
            if answer.abstained or not answer.text.strip():
                correct = False  # no judge call needed: nothing to grade
            else:
                verdict = judge.grade(q.question, q.expected_answer, answer.text)
                judged, correct, reason = True, verdict.correct, verdict.reason

        results.append(
            QuestionResult(
                id=q.id,
                dataset=q.dataset,
                document=q.document,
                type=q.type,
                is_unanswerable=q.is_unanswerable,
                abstained=answer.abstained,
                answer_text=answer.text,
                retrieved=answer.chunks,
                recall=recall,
                reciprocal_rank=rr,
                judged=judged,
                correct=correct,
                judge_reason=reason,
                error=error,
            )
        )
    return results


def git_info() -> dict[str, Any]:
    """The current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def build_report(
    results: list[QuestionResult],
    *,
    pipeline_name: str,
    datasets: list[str],
    k: int,
    judge_model: str | None,
    started: datetime,
) -> dict[str, Any]:
    return {
        "run": {
            "started_at": started.isoformat(timespec="seconds"),
            "pipeline": pipeline_name,
            "datasets": datasets,
            "k": k,
            "judge": {"enabled": judge_model is not None, "model": judge_model},
            "git": git_info(),
        },
        "summary": summarize(results),
        "by_dataset": summarize_by(results, lambda r: r.dataset),
        "by_type": summarize_by(results, lambda r: r.type),
        "by_document": summarize_by(results, lambda r: r.document),
        "results": [r.model_dump() for r in results],
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_summary(report: dict[str, Any], out_path: Path) -> None:
    """Print counts and scores only."""
    run, summary = report["run"], report["summary"]
    judge = run["judge"]["model"] if run["judge"]["enabled"] else "off"
    print(
        f"pipeline={run['pipeline']}  datasets={','.join(run['datasets'])}  "
        f"k={run['k']}  judge={judge}"
    )
    print(
        f"questions: {summary['n_questions']} "
        f"({summary['n_answerable']} answerable, {summary['n_unanswerable']} unanswerable, "
        f"{summary['n_errors']} errors)"
    )
    print(f"recall@{run['k']}: {_fmt(summary['recall_at_k'])}   MRR: {_fmt(summary['mrr'])}")
    print(
        f"abstains on unanswerable: {_fmt(summary['abstain_rate_on_unanswerable'])}   "
        f"wrongly abstains on answerable: {_fmt(summary['false_abstain_rate_on_answerable'])}"
    )
    print(
        f"correct on answerable (judge): {_fmt(summary['correct_rate_on_answerable'])}   "
        f"judge calls: {summary['n_judge_calls']}"
    )
    for name, group in report["by_dataset"].items():
        print(
            f"  {name}: n={group['n_questions']}  recall={_fmt(group['recall_at_k'])}  "
            f"mrr={_fmt(group['mrr'])}  abstain={_fmt(group['abstain_rate_on_unanswerable'])}"
        )
    print(f"score file: {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--dataset", choices=[*DATASET_FILES, "all"], default="all")
    parser.add_argument("--pipeline", choices=PIPELINES, default="stub")
    parser.add_argument("-k", type=int, default=5, help="retrieval cutoff (default 5)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")

    datasets = list(DATASET_FILES) if args.dataset == "all" else [args.dataset]
    questions = load_datasets(datasets)
    pipeline = build_pipeline(args.pipeline, questions)

    started = datetime.now(UTC)
    results = evaluate(pipeline, questions, args.k)
    report = build_report(
        results,
        pipeline_name=pipeline.name,
        datasets=datasets,
        k=args.k,
        judge_model=None,
        started=started,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out_dir / f"{stamp}_{'+'.join(datasets)}_{pipeline.name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
