"""Run the evaluation: ``uv run python -m eval.run``.

Sends every question to a pipeline, scores the results and writes a score file to
eval/results/ (git-ignored). The console shows only counts and scores. It never prints
question or answer text.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.datasets import DATASET_FILES, EvalQuestion, load_datasets
from eval.judge import (
    PROMPT_VERSION,
    CachedJudge,
    DryRunJudge,
    JudgeCache,
    JudgeError,
    make_openai_judge,
)
from eval.judge_base import Judge
from eval.metrics import (
    QuestionResult,
    recall_at_k,
    reciprocal_rank,
    summarize,
    summarize_by,
)
from eval.stub import OraclePipeline, StubPipeline, WrongNumbersPipeline, WrongSwapPipeline
from src.common.config import get_settings
from src.common.interfaces import Pipeline
from src.common.types import Answer

RESULTS_DIR = Path(__file__).parent / "results"
PIPELINES = ["stub", "oracle", "wrong-numbers", "wrong-swap"]


def build_pipeline(name: str, questions: list[EvalQuestion]) -> Pipeline:
    if name == "stub":
        return StubPipeline()
    if name == "oracle":
        return OraclePipeline(questions)
    if name == "wrong-numbers":
        return WrongNumbersPipeline(questions)
    if name == "wrong-swap":
        return WrongSwapPipeline(questions)
    raise ValueError(f"unknown pipeline {name!r}; choose from {PIPELINES}")


def evaluate(
    pipeline: Pipeline,
    questions: list[EvalQuestion],
    k: int,
    judge: Judge | None = None,
) -> list[QuestionResult]:
    """Ask every question and score the answers. A crash on one question is recorded, not fatal."""
    results = []
    reports_cost = callable(getattr(pipeline, "cost_so_far", None))
    for q in questions:
        error = None
        spent_before = pipeline.cost_so_far() if reports_cost else None  # type: ignore[attr-defined]
        started = time.perf_counter()
        try:
            answer = pipeline.answer(q.question)
        except Exception as exc:  # record the type only, never the message
            error = type(exc).__name__
            answer = Answer(text="", abstained=False, chunks=[])
        latency = time.perf_counter() - started
        cost = None
        if spent_before is not None:
            spent_after = pipeline.cost_so_far()  # type: ignore[attr-defined]
            cost = None if spent_after is None else max(0.0, spent_after - spent_before)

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

        # Faithfulness: only for answers that make claims (not abstentions), and only when the
        # pipeline gave us the passage text it was shown.
        faithful, faithful_reason = None, None
        passages = [c.text for c in answer.chunks if c.text]
        if judge is not None and not answer.abstained and answer.text.strip() and passages:
            checked = judge.check_faithfulness(passages, answer.text)
            faithful, faithful_reason = checked.correct, checked.reason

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
                faithful=faithful,
                faithfulness_reason=faithful_reason,
                latency_seconds=round(latency, 4),
                cost_usd=cost,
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
    judge_info: dict[str, Any] | None,
    started: datetime,
) -> dict[str, Any]:
    """Build the score file content. ``judge_info`` is None when the judge was off."""
    judge = (
        {"enabled": False, "model": None} if judge_info is None else {"enabled": True, **judge_info}
    )
    return {
        "run": {
            "started_at": started.isoformat(timespec="seconds"),
            "pipeline": pipeline_name,
            "datasets": datasets,
            "k": k,
            "judge": judge,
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
        f"answers judged: {summary['n_judge_calls']}"
    )
    if run["judge"]["enabled"]:
        print(
            f"judge accepted {_fmt(summary['correct_rate_among_judged'])} of the "
            f"{summary['n_judge_calls']} answers it saw"
        )
        print(
            f"faithfulness (every claim supported by its passages): "
            f"{_fmt(summary['faithfulness_rate'])} of {summary['n_faithfulness_checks']} "
            "answers checked"
        )
        print(
            f"judge: {run['judge']['new_calls']} new paid calls, "
            f"{run['judge']['cache_hits']} answered from the cache"
        )
    if summary["total_cost_usd"] is not None:
        print(
            f"pipeline cost: ${summary['total_cost_usd']:.4f} in total, "
            f"${summary['mean_cost_usd_per_question']:.4f} per question   "
            f"mean latency: {_fmt(summary['mean_latency_seconds'])}s"
        )
    for name, group in report["by_dataset"].items():
        print(
            f"  {name}: n={group['n_questions']}  recall={_fmt(group['recall_at_k'])}  "
            f"mrr={_fmt(group['mrr'])}  abstain={_fmt(group['abstain_rate_on_unanswerable'])}"
        )
    print(f"score file: {out_path}")


def print_dry_run(judge: DryRunJudge, max_calls: int) -> int:
    """Print what a judged run would cost. Nothing was sent anywhere."""
    estimate = judge.estimate()
    print(f"dry run for judge model {judge.model}")
    print(f"answers to judge: {estimate.calls + judge.cached}")
    print(f"already in the cache (free): {judge.cached}")
    print(f"new paid calls: {estimate.calls}   estimated input tokens: {estimate.input_tokens}")
    if estimate.low_usd is None or estimate.high_usd is None:
        print("no price is known for this model, so the cost cannot be estimated")
    else:
        print(
            f"estimated cost: ${estimate.low_usd:.4f} to ${estimate.high_usd:.4f} "
            "(rough estimate; prices change)"
        )
    if estimate.calls > max_calls:
        print(f"warning: needs more than --max-judge-calls ({max_calls}); a real run would stop")
    print("nothing was sent to any model and no score file was written")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--dataset", choices=[*DATASET_FILES, "all"], default="all")
    parser.add_argument("--pipeline", choices=PIPELINES, default="stub")
    parser.add_argument("-k", type=int, default=5, help="retrieval cutoff (default 5)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--judge", action="store_true", help="grade answers with the LLM judge (costs money)"
    )
    parser.add_argument(
        "--judge-dry-run",
        action="store_true",
        help="estimate the judge cost without calling any model or writing a score file",
    )
    parser.add_argument(
        "--max-judge-calls",
        type=int,
        default=250,
        help="stop if more than this many paid judge calls are needed (default 250)",
    )
    parser.add_argument("--judge-model", default=None, help="override JUDGE_MODEL from .env")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    if args.max_judge_calls < 0:
        parser.error("--max-judge-calls cannot be negative")
    if args.judge and args.judge_dry_run:
        parser.error("use either --judge or --judge-dry-run, not both")

    datasets = list(DATASET_FILES) if args.dataset == "all" else [args.dataset]
    questions = load_datasets(datasets)
    pipeline = build_pipeline(args.pipeline, questions)

    # The judge is off unless asked for. A plain run never reads .env or contacts OpenAI.
    judge: Judge | None = None
    judge_info: dict[str, Any] | None = None
    if args.judge or args.judge_dry_run:
        settings = get_settings()
        model = args.judge_model or settings.judge_model
        effort = settings.judge_reasoning_effort
        cache = JudgeCache(args.out_dir / "judge_cache.jsonl")
        if args.judge_dry_run:
            judge = DryRunJudge(model, cache, effort)
        else:
            try:
                inner = make_openai_judge(model, effort, settings.openai_api_key)
            except JudgeError as exc:
                print(f"judge error: {exc}")
                return 2
            judge = CachedJudge(inner, cache, args.max_judge_calls, effort)

    started = datetime.now(UTC)
    try:
        results = evaluate(pipeline, questions, args.k, judge)
    except JudgeError as exc:
        print(f"judge error: {exc}")
        print("no score file was written")
        return 2

    if isinstance(judge, DryRunJudge):
        return print_dry_run(judge, args.max_judge_calls)

    if isinstance(judge, CachedJudge):
        judge_info = {
            "model": judge.model,
            "reasoning_effort": effort,
            "prompt_version": PROMPT_VERSION,
            "new_calls": judge.calls,
            "cache_hits": judge.cache_hits,
        }
    report = build_report(
        results,
        pipeline_name=pipeline.name,
        datasets=datasets,
        k=args.k,
        judge_info=judge_info,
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
