"""Run the evaluation: ``uv run python -m eval.run``.

Sends every question to a pipeline, scores the results and writes a score file to
eval/results/ (git-ignored). The console shows only counts and scores. It never prints
question, answer or passage text.

Pipelines that cost money (``naive``) need ``--yes``, stop at ``--max-cost-usd``, and save their
answers in a local cache, so a rerun of an unchanged setup is free. ``--dry-run`` estimates the
cost first without generating any answer.

``--retrieval-only`` scores the pipeline's search alone, for free: no answer model and no judge.
Every arm searches with the same question vectors, embedded once and kept in the database's
embedding cache (keyed by workspace, embedding model and the hash of the question; no question
text is stored). If a question has no stored vector yet, the run shows how many and what
embedding them would cost, and stops unless ``--yes`` is given.
"""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from eval.answer_cache import AnswerCache, BudgetExceeded, CachedPipeline, corpus_fingerprint
from eval.datasets import DATASET_FILES, EvalQuestion, load_datasets
from eval.experiments import rerank as reranking
from eval.experiments.hybrid import (
    KEYWORD_LIST_SIZE,
    RRF_CONSTANT,
    VECTOR_LIST_SIZE,
    hybrid_search,
    keyword_search,
)
from eval.judge import (
    PROMPT_VERSION,
    CachedJudge,
    DollarCapReached,
    DryRunJudge,
    JudgeCache,
    JudgeError,
    JudgeUsage,
    RevisedJudge,
    build_faithfulness_prompt_f2,
    cache_key,
    cache_key_v2,
    estimate_cost,
    estimate_tokens,
    faithfulness_cache_key,
    faithfulness_cache_key_f2,
    make_openai_invoke,
    make_openai_judge,
)
from eval.judge import build_prompt_v2 as build_judge_prompt_v2
from eval.judge_base import Judge
from eval.metrics import (
    QuestionResult,
    answers_citing_ranks,
    citation_summary,
    is_correct_and_supported,
    recall_at_k,
    reciprocal_rank,
    row10_rules,
    row12_control_pilot_breaks,
    row12_control_rules,
    row_scores,
    summarize,
    summarize_by,
)
from eval.stub import OraclePipeline, StubPipeline, WrongNumbersPipeline, WrongSwapPipeline
from src.agent.graph import (
    BASELINE_LABEL,
    NEW_STEPS,
    GraphPipeline,
    GraphSettings,
    cache_label,
)
from src.common.config import Settings, get_settings
from src.common.db import make_engine, make_session_factory, scope_to_workspace
from src.common.interfaces import Pipeline, Reranker
from src.common.models import TEXT_SEARCH_CONFIG, Chunk, Document
from src.common.types import Answer
from src.generation.answer import (
    ABSTAIN_REPLY,
    ANSWER_PROMPT_VERSION,
    ANSWER_PROMPT_VERSION_V2,
    ANSWER_PROMPT_VERSION_V3,
    ANSWER_SCHEMA,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V3,
    build_prompt,
)
from src.generation.llm import (
    LLM,
    MAX_ANSWER_TOKENS,
    LLMError,
    LLMResult,
    OpenAILLM,
    StructuredLLM,
    llm_cost_usd,
)
from src.generation.naive import TOP_K, NaivePipeline
from src.ingestion.cache import CachePlan, EmbeddingCache, embed_with_cache, text_sha256
from src.ingestion.chunking import EMBEDDING_MODEL, Encoder, TiktokenEncoder
from src.ingestion.embedder import EMBEDDING_MODELS, EmbeddingResult, OpenAIEmbedder
from src.ingestion.embedder import cost_usd as embedding_cost_usd
from src.ingestion.embedder import embedding_model as embedding_spec
from src.retrieval.vector import SearchHit, as_retrieved, search

RESULTS_DIR = Path(__file__).parent / "results"
PIPELINES = ["stub", "oracle", "wrong-numbers", "wrong-swap", "naive", "graph"]
# How the naive pipeline finds its chunks. "vector" is row 1 and the default.
RETRIEVALS = ["vector", "hybrid", "rerank"]
# The settings of hybrid search, fixed in eval/notes/retrieval.md (row 5). They are written into
# every hybrid score file and into the answer-cache key of a hybrid run, never into a vector run's.
HYBRID_SETTINGS = {
    "vector_list_size": VECTOR_LIST_SIZE,
    "keyword_list_size": KEYWORD_LIST_SIZE,
    "rrf_constant": RRF_CONSTANT,
    "text_search_config": TEXT_SEARCH_CONFIG,
}
# The settings of the reranker, fixed in eval/notes/retrieval.md (row 6). Written into every rerank
# score file. A rerank run is retrieval only: a paid, reranked run exists only if the change is
# kept.
RERANK_SETTINGS = {
    "model": reranking.MODEL_NAME,
    "model_revision": reranking.MODEL_REVISION,
    "candidates": reranking.CANDIDATES,
    "max_length": reranking.MAX_LENGTH,
    "special_tokens": reranking.SPECIAL_TOKENS,
    "device": "cpu",
}
# The keep rule's memory limit: 2 GB means 2,000 MB (decimal), measured as the peak working set
# of the whole evaluation process.
RERANK_PEAK_MEMORY_LIMIT_MB = 2000
# What to run to store the rows of a model other than the default one.
REEMBED_COMMAND = {"text-embedding-3-small+meta-v1": "python -m eval.reembed --variant meta"}
# Each question set searches its own workspace of stored documents.
WORKSPACES = {"golden": "eval-golden", "financebench": "eval-financebench"}
DEFAULT_MAX_COST_USD = 1.50
DEFAULT_MAX_JUDGE_CALLS = 500
# Answer lengths assumed for cost estimates. The model's replies are capped at 600 tokens.
ANSWER_TOKENS_LOW = 20
ANSWER_TOKENS_HIGH = 600
# A correctness check sends the question, the reference and the answer: a few hundred tokens.
CORRECTNESS_CHECK_TOKENS = 400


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


def select_questions(questions: list[EvalQuestion], limit: int | None) -> list[EvalQuestion]:
    """At most ``limit`` questions per dataset, spread evenly through each one.

    Taking the first N would test a single document (the first 15 golden questions all come from
    one paper). Evenly spread picks cover every document and kind of question, and are the same
    every time.
    """
    if limit is None:
        return questions
    by_dataset: dict[str, list[EvalQuestion]] = {}
    for q in questions:
        by_dataset.setdefault(q.dataset, []).append(q)
    chosen: list[EvalQuestion] = []
    for group in by_dataset.values():
        n = len(group)
        chosen.extend(group if limit >= n else [group[i * n // limit] for i in range(limit)])
    return chosen


def evaluate(
    pipeline: Pipeline,
    questions: list[EvalQuestion],
    k: int,
    judge: Judge | None = None,
    *,
    stop_on_error: bool = False,
) -> list[QuestionResult]:
    """Ask every question and score the answers. A crash on one question is recorded, not fatal,
    unless ``stop_on_error`` (row 10 onward): then the first failed call stops the whole run."""
    results = []
    reports_cost = callable(getattr(pipeline, "cost_so_far", None))
    for q in questions:
        error = None
        spent_before = pipeline.cost_so_far() if reports_cost else None  # type: ignore[attr-defined]
        started = time.perf_counter()
        try:
            answer = pipeline.answer(q.question)
        except BudgetExceeded:
            raise  # stop the whole run: the answers finished so far are already saved
        except Exception as exc:  # record the type only, never the message
            if stop_on_error:
                raise
            error = type(exc).__name__
            answer = Answer(text="", abstained=False, chunks=[])
        latency = time.perf_counter() - started
        remembered = getattr(pipeline, "last_latency_seconds", None)
        if remembered is not None:  # a reused answer reports how long it originally took
            latency = remembered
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
            if answer.abstained or answer.parse_failed or not answer.text.strip():
                correct = False  # no judge call needed: nothing to grade
            else:
                verdict = judge.grade(q.question, q.expected_answer, answer.text)
                judged, correct, reason = True, verdict.correct, verdict.reason

        # Faithfulness: only for answers that make claims (not abstentions), and only when the
        # pipeline gave us the passage text it was shown.
        faithful, faithful_reason = None, None
        passages = [c.text for c in answer.chunks if c.text]
        if (
            judge is not None
            and not answer.abstained
            and not answer.parse_failed
            and answer.text.strip()
            and passages
        ):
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
                citations=answer.citations,
                parse_failed=answer.parse_failed,
            )
        )
    return results


# --- the naive pipeline, with its cache and spending cap -------------------------------------


class DryRunLLM:
    """Stands in for the answer model during --dry-run: counts prompt tokens, sends nothing."""

    def __init__(self, model: str, encoder: Encoder) -> None:
        self.model = model
        self._encoder = encoder
        self.calls = 0
        self.input_tokens = 0

    def generate(self, system: str, user: str) -> LLMResult:
        tokens = len(self._encoder.encode(system)) + len(self._encoder.encode(user))
        self.calls += 1
        self.input_tokens += tokens
        return LLMResult(text=ABSTAIN_REPLY, input_tokens=tokens, output_tokens=0)


def new_pipeline_info(settings: Settings, k: int, retrieval: str = "vector") -> dict[str, Any]:
    """What a naive run is made of, and (filled in as it runs) what it did and spent."""
    return {
        "answer_model": settings.answer_model,
        "reasoning_effort": settings.answer_reasoning_effort,
        "embedding_model": EMBEDDING_MODEL,
        "k": k,
        "retrieval": retrieval,
        **(HYBRID_SETTINGS if retrieval == "hybrid" else {}),
        "prompt_version": ANSWER_PROMPT_VERSION,
        "cache_hits": 0,
        "cache_misses": 0,
        "spent_this_run_usd": 0.0,
        "reported_cost_usd": 0.0,
    }


def naive_key_parts(
    settings: Settings, workspace: str, k: int, retrieval: str = "vector"
) -> dict[str, Any]:
    """Everything that makes a naive answer what it is: the answer-cache key is made from this.

    A vector run's parts are exactly what they were before hybrid search existed, so its saved
    answers are still found. A hybrid run adds its own, so it never reuses (or overwrites) them.
    """
    parts: dict[str, Any] = {
        "pipeline": "naive",
        "workspace": workspace,
        "answer_model": settings.answer_model,
        "reasoning_effort": settings.answer_reasoning_effort,
        "embedding_model": EMBEDDING_MODEL,
        "k": k,
        "prompt_version": ANSWER_PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
    }
    if retrieval == "hybrid":
        parts.update({"retrieval": "hybrid", **HYBRID_SETTINGS})
    return parts


def build_naive_pipeline(
    *,
    workspace: str,
    settings: Settings,
    sessions: sessionmaker[Session],
    cache: AnswerCache,
    k: int,
    llm: LLM,
    remaining_usd: float,
    read_only: bool,
    retrieval: str = "vector",
) -> CachedPipeline:
    """The naive pipeline for one workspace, wrapped in the answer cache."""
    if retrieval not in ("vector", "hybrid"):
        raise ValueError("the naive pipeline answers from vector or hybrid search only")
    inner = NaivePipeline(
        session_factory=sessions,
        workspace_id=workspace,
        embedder=OpenAIEmbedder(settings.openai_api_key),  # type: ignore[arg-type]  # checked by caller
        llm=llm,
        k=k,
        retriever=hybrid_search if retrieval == "hybrid" else None,
    )
    return CachedPipeline(
        inner,
        cache,
        key_parts=naive_key_parts(settings, workspace, k, retrieval),
        fingerprint=corpus_fingerprint(sessions, workspace, EMBEDDING_MODEL),
        session_factory=sessions,
        workspace_id=workspace,
        max_spend_usd=remaining_usd,
        read_only=read_only,
    )


def run_naive(
    questions: list[EvalQuestion],
    *,
    k: int,
    settings: Settings,
    sessions: sessionmaker[Session],
    cache: AnswerCache,
    max_cost_usd: float,
    dry_llm: DryRunLLM | None,
    judge: Judge | None,
    info: dict[str, Any],
    retrieval: str = "vector",
) -> list[QuestionResult]:
    """Run each dataset's questions through the naive pipeline for its own workspace."""
    results: list[QuestionResult] = []
    for dataset in dict.fromkeys(q.dataset for q in questions):
        group = [q for q in questions if q.dataset == dataset]
        pipeline = build_naive_pipeline(
            workspace=WORKSPACES[dataset],
            settings=settings,
            sessions=sessions,
            cache=cache,
            k=k,
            llm=dry_llm
            or OpenAILLM(
                settings.openai_api_key,  # type: ignore[arg-type]  # checked by caller
                settings.answer_model,
                settings.answer_reasoning_effort,
            ),
            remaining_usd=float("inf")
            if dry_llm
            else max(0.0, max_cost_usd - info["spent_this_run_usd"]),
            read_only=dry_llm is not None,  # a dry run must not save its pretend answers
            retrieval=retrieval,
        )
        try:
            results.extend(evaluate(pipeline, group, k, judge))
        finally:  # keep the books right even when the run stops part-way
            info["cache_hits"] += pipeline.cache_hits
            info["cache_misses"] += pipeline.cache_misses
            info["spent_this_run_usd"] += pipeline.spent_this_run
            info["reported_cost_usd"] += pipeline.cost_so_far() or 0.0
    return results


def print_pipeline_dry_run(
    info: dict[str, Any], dry: DryRunLLM, questions: list[EvalQuestion], judge_model: str
) -> int:
    """What a real run would cost. No answer was generated and no judge was called."""
    answerable = sum(not q.is_unanswerable for q in questions)
    model = dry.model
    in_cost = llm_cost_usd(model, dry.input_tokens, 0)
    low = llm_cost_usd(model, dry.input_tokens, dry.calls * ANSWER_TOKENS_LOW)
    high = llm_cost_usd(model, dry.input_tokens, dry.calls * ANSWER_TOKENS_HIGH)
    print(f"dry run for the naive pipeline ({model}, retrieval k={info['k']})")
    print(f"questions: {len(questions)}   answers already cached (free): {info['cache_hits']}")
    print(f"answers to generate: {dry.calls}   exact prompt tokens: {dry.input_tokens:,}")
    if in_cost is None or low is None or high is None:
        print("no price is known for this model, so the cost cannot be estimated")
        return 0
    embedding = max(0.0, info["spent_this_run_usd"] - in_cost)
    print(f"  question embeddings (just paid for this estimate): about ${embedding:.5f}")
    print(f"  generating the answers: ${low:.4f} to ${high:.4f}")

    faith = estimate_cost(judge_model, dry.calls, dry.input_tokens)
    correct = estimate_cost(judge_model, answerable, answerable * CORRECTNESS_CHECK_TOKENS)
    if faith.low_usd is not None and correct.low_usd is not None:
        print(
            f"  judging with {judge_model} (if you add --judge): about "
            f"${faith.low_usd + correct.low_usd:.4f} to ${faith.high_usd + correct.high_usd:.4f}"
        )
        low += faith.low_usd + correct.low_usd
        high += faith.high_usd + correct.high_usd
    print(f"estimated total: ${low:.4f} to ${high:.4f}   (rough: answer lengths are assumed)")
    print("nothing was generated, nothing was judged, no score file was written")
    return 0


# --- retrieval only: the search alone, from stored question vectors --------------------------

RETRIEVAL_ONLY_SUFFIX = "-retrieval-only"
# Scores that need an answer. A retrieval-only run gives none, so they are left empty.
ANSWER_SCORES = (
    "abstain_rate_on_unanswerable",
    "false_abstain_rate_on_answerable",
    "correct_rate_on_answerable",
)


@dataclass(frozen=True)
class QuestionVectorPlan:
    """The questions of one workspace and which of their vectors are already stored."""

    workspace: str
    questions: list[EvalQuestion]
    token_counts: list[int]
    plan: CachePlan

    @property
    def missing(self) -> int:
        return len(self.plan.to_send)

    @property
    def missing_tokens(self) -> int:
        return sum(self.token_counts[p] for p in self.plan.to_send)


def plan_question_vectors(
    questions: list[EvalQuestion],
    cache: EmbeddingCache,
    encoder: Encoder,
    model: str = EMBEDDING_MODEL,
) -> list[QuestionVectorPlan]:
    """Look up every question's stored vector for this model, per workspace. Reads only."""
    plans = []
    for dataset in dict.fromkeys(q.dataset for q in questions):
        group = [q for q in questions if q.dataset == dataset]
        counts = [len(encoder.encode(q.question)) for q in group]
        workspace = WORKSPACES[dataset]
        plan = cache.plan(workspace, model, [q.question for q in group], counts)
        plans.append(QuestionVectorPlan(workspace, group, counts, plan))
    return plans


def retrieval_result(
    q: EvalQuestion, hits: list[SearchHit], k: int, latency: float
) -> QuestionResult:
    """What a search alone scored on one question: no answer and no judge."""
    chunks = as_retrieved(hits)
    recall = rr = None
    if not q.is_unanswerable:
        recall = recall_at_k(q.document, q.pages, chunks, k)
        rr = reciprocal_rank(q.document, q.pages, chunks, k)
    return QuestionResult(
        id=q.id,
        dataset=q.dataset,
        document=q.document,
        type=q.type,
        is_unanswerable=q.is_unanswerable,
        abstained=False,
        answer_text="",
        retrieved=chunks,
        recall=recall,
        reciprocal_rank=rr,
        latency_seconds=round(latency, 4),
    )


def load_reranker() -> Reranker:
    """The real reranker, from the local cache. Tests replace this with a fake."""
    return reranking.load_bge_reranker()


def latency_summary(seconds: list[float]) -> dict[str, Any]:
    """Median, slowest and mean of a list of times, rounded to the microsecond."""
    if not seconds:
        return {"n": 0, "median": None, "slowest": None, "mean": None}
    return {
        "n": len(seconds),
        "median": round(statistics.median(seconds), 6),
        "slowest": round(max(seconds), 6),
        "mean": round(sum(seconds) / len(seconds), 6),
    }


def peak_memory() -> dict[str, Any]:
    """The peak working set of this process so far, from psutil (None if psutil is missing).

    On Windows psutil reports the true peak. Elsewhere it has none, so the operating system's
    own maximum resident size is used, and the source says so.
    """
    try:
        import psutil
    except ImportError:
        return {"peak_memory_bytes": None, "peak_memory_source": "unavailable"}
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        return {"peak_memory_bytes": int(peak), "peak_memory_source": "psutil peak_wset"}
    import resource  # not on Windows, which always has peak_wset

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, kilobytes on Linux
    return {"peak_memory_bytes": int(maximum * scale), "peak_memory_source": "resource ru_maxrss"}


def search_only(
    questions: list[EvalQuestion],
    vectors: list[list[float]],
    *,
    workspace: str,
    sessions: sessionmaker[Session],
    k: int,
    retrieval: str = "vector",
    keyword_only: list[QuestionResult] | None = None,
    reranker: Reranker | None = None,
    added_latency: dict[str, float] | None = None,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[QuestionResult]:
    """Score the search of each question, with no answer and no judge.

    ``retrieval`` is "vector" (row 1's search), "hybrid" or "rerank". For a hybrid run,
    ``keyword_only`` may be a list that receives the keyword list alone, scored the same way: a
    diagnostic. For a rerank run, ``added_latency`` receives, per question id, the seconds of the
    reranking step alone.
    """
    results = []
    for q, vector in zip(questions, vectors, strict=True):
        started = time.perf_counter()
        with sessions() as session:
            if retrieval == "rerank":
                assert reranker is not None
                reranked = reranking.rerank_search(
                    session,
                    reranker=reranker,
                    workspace_id=workspace,
                    question=q.question,
                    query_embedding=vector,
                    embedding_model=embedding_model,
                    k=k,
                )
                hits = reranked.hits
                if added_latency is not None:
                    added_latency[q.id] = reranked.seconds
            elif retrieval == "hybrid":
                hits = hybrid_search(
                    session,
                    workspace_id=workspace,
                    question=q.question,
                    query_embedding=vector,
                    embedding_model=embedding_model,
                    k=k,
                )
            else:
                hits = search(
                    session,
                    workspace_id=workspace,
                    query_embedding=vector,
                    embedding_model=embedding_model,
                    k=k,
                )
        results.append(retrieval_result(q, hits, k, time.perf_counter() - started))
        if keyword_only is not None:
            started = time.perf_counter()
            with sessions() as session:
                keyword_hits = keyword_search(
                    session,
                    workspace_id=workspace,
                    question=q.question,
                    query_embedding=vector,
                    embedding_model=embedding_model,
                    k=k,
                )
            keyword_only.append(retrieval_result(q, keyword_hits, k, time.perf_counter() - started))
    return results


def keyword_diagnostic(results: list[QuestionResult], k: int) -> dict[str, Any]:
    """Scores of the keyword list alone. A diagnostic that explains row 5, never a row."""

    def scores(group: list[QuestionResult]) -> dict[str, Any]:
        summary = summarize(group)
        summary.update(dict.fromkeys(ANSWER_SCORES))  # nothing was answered
        return summary

    by_dataset: dict[str, list[QuestionResult]] = {}
    for r in results:
        by_dataset.setdefault(r.dataset, []).append(r)
    return {
        "keyword_only": {
            "k": k,
            "note": "keyword search alone (the top k of the keyword list); a diagnostic, not a row",
            "summary": scores(results),
            "by_dataset": {name: scores(g) for name, g in sorted(by_dataset.items())},
        }
    }


def run_retrieval_only(
    questions: list[EvalQuestion],
    *,
    k: int,
    yes: bool,
    max_cost_usd: float,
    retrieval: str = "vector",
    embedding_model: str = EMBEDDING_MODEL,
) -> tuple[list[QuestionResult], dict[str, Any], dict[str, Any] | None] | int:
    """Score the naive pipeline's search. Returns an exit code if it stopped early.

    On success: the results, what the run was made of and spent, and the diagnostics: the
    keyword-only scores of a hybrid run, or the added latency and peak memory of a rerank run.
    """
    sessions = make_session_factory(make_engine())
    problem = check_workspaces(
        sessions, list(dict.fromkeys(q.dataset for q in questions)), embedding_model
    )
    if problem:
        print(problem)
        return 2
    cache = EmbeddingCache(sessions)
    # The questions are embedded with the model the chosen one names for them: itself, except for
    # the labelled variant of row 8, whose questions are the plain small model's (the baseline's).
    question_model = embedding_spec(embedding_model).questions_with
    # All models count tokens with the same tokenizer (cl100k_base), so one encoder serves.
    plans = plan_question_vectors(questions, cache, TiktokenEncoder(), question_model)
    missing = sum(p.missing for p in plans)
    missing_tokens = sum(p.missing_tokens for p in plans)
    embedder: OpenAIEmbedder | None = None
    if missing:
        estimate = embedding_cost_usd(missing_tokens, question_model)
        print(
            f"{missing} of {len(questions)} question vectors are not stored yet ({question_model})"
        )
        print(
            f"embedding them would send {missing_tokens:,} tokens to OpenAI: about ${estimate:.6f}"
        )
        if not yes:
            print("nothing was sent and no score file was written; add --yes to embed them once")
            return 2
        if estimate > max_cost_usd:
            print(f"stopped: that is more than the --max-cost-usd cap of ${max_cost_usd}")
            return 2
        settings = get_settings()
        if settings.openai_api_key is None:
            print("OPENAI_API_KEY is not set in .env")
            return 2
        embedder = OpenAIEmbedder(settings.openai_api_key, question_model)

    reranker: Reranker | None = None
    load_seconds = 0.0
    if retrieval == "rerank":  # loaded only now, after every check that can stop the run
        loading = time.perf_counter()
        try:
            reranker = load_reranker()
        except reranking.RerankerUnavailable as exc:
            print(f"reranker error: {exc}")
            print("no score file was written")
            return 2
        load_seconds = time.perf_counter() - loading

    results: list[QuestionResult] = []
    keyword_results: list[QuestionResult] | None = [] if retrieval == "hybrid" else None
    added_latency: dict[str, float] = {}
    billed = 0
    for p in plans:
        if p.missing:
            assert embedder is not None
            texts = [q.question for q in p.questions]
            bought = embed_with_cache(
                embedder, cache, p.workspace, question_model, texts, p.token_counts
            )
            billed += bought.billed_tokens
            vectors = bought.vectors
        else:
            vectors = [p.plan.found[h][0] for h in p.plan.hashes]
        results.extend(
            search_only(
                p.questions,
                vectors,
                workspace=p.workspace,
                sessions=sessions,
                k=k,
                retrieval=retrieval,
                keyword_only=keyword_results,
                reranker=reranker,
                added_latency=added_latency,
                embedding_model=embedding_model,
            )
        )
    all_counts = [n for p in plans for n in p.token_counts]
    mean_tokens = sum(all_counts) / len(all_counts) if all_counts else 0.0
    info = {
        "retrieval": retrieval,
        **(HYBRID_SETTINGS if retrieval == "hybrid" else {}),
        **(RERANK_SETTINGS if retrieval == "rerank" else {}),
        "embedding_model": embedding_model,
        "question_model": question_model,
        # The model names the API replies gave, as recorded by the embedder (empty if nothing
        # was embedded in this run).
        "embedding_model_reported_by_api": list(getattr(embedder, "reported_models", [])),
        "k": k,
        "question_vectors_stored_before": len(questions) - missing,
        "question_vectors_embedded_now": missing,
        "embedding_tokens_billed": billed,
        "spent_this_run_usd": round(embedding_cost_usd(billed, question_model), 9),
        # Reported, not part of any rule: what embedding one question costs with this model.
        "question_tokens_mean": round(mean_tokens, 2),
        "embedding_cost_per_question_usd": round(
            mean_tokens * embedding_spec(question_model).price_per_million / 1_000_000, 9
        ),
    }
    diagnostics = None if keyword_results is None else keyword_diagnostic(keyword_results, k)
    if retrieval == "rerank":
        diagnostics = rerank_diagnostic(added_latency, load_seconds)
    return results, info, diagnostics


def rerank_diagnostic(added_latency: dict[str, float], load_seconds: float) -> dict[str, Any]:
    """What the reranker cost: the time it added to each question, and the process's peak memory."""
    try:
        import torch

        threads: int | None = torch.get_num_threads()
    except ImportError:
        threads = None
    memory = peak_memory()
    peak_bytes = memory["peak_memory_bytes"]
    return {
        "rerank": {
            "added_latency_seconds": latency_summary(list(added_latency.values())),
            "added_latency_by_question": {q: round(v, 6) for q, v in added_latency.items()},
            "model_load_seconds": round(load_seconds, 3),
            "torch_threads": threads,
            **memory,
            "peak_memory_mb": None if peak_bytes is None else round(peak_bytes / 1e6, 1),
            "peak_memory_limit_mb": RERANK_PEAK_MEMORY_LIMIT_MB,
        }
    }


# --- the baseline as a graph: a check, not a row ---------------------------------------------
#
# Row 1's pipeline runs as a graph (src/agent/graph.py) with every new step off, and is compared
# with row 1 question by question. It never pays: the answer model is replaced by one that
# refuses, question vectors come only from the embedding cache, and verdicts only from the judge
# cache. Anything not cached stops the check before it would cost money.
#
# Check A (exact, the registered check): answers, chunks, recall, MRR and every verdict
#   (v1/f1 and v2/f2) equal row 1's, for all 197 questions.
# Check B (the retrieve step run for real, from stored question vectors): the same top 5 in the
#   same order, except for the three questions known to differ (stored vectors differ from row
#   1's by rounding, as the retrieval-only reproduction of row 1 in eval/notes/retrieval.md
#   records).
# Check C: the prompt the graph would send, built from the chunks its retrieve step returned,
#   equals byte for byte the prompt the old pipeline builds from row 1's stored chunks, whenever
#   the chunks are the same.

GRAPH_CAP_USD = 0.01
GRAPH_RETRIEVAL_EXCEPTIONS = frozenset({"nist-02", "fb-01488", "fb-00552"})
ROW1_RUN_FILE = RESULTS_DIR / "20261129T045027Z_golden+financebench_naive.json"
ROW1_REJUDGED_FILE = RESULTS_DIR / "calibration" / "row1_rejudged_v2_f2.json"
# Row 10's full run: the baseline of the row 12 control.
ROW10_SCORE_FILE = RESULTS_DIR / "20261204T173323Z_golden+financebench_graph-citation-full.json"
JUDGE_KINDS = ("v1", "f1", "v2", "f2")


class PaidCallRefused(BudgetExceeded):
    """The graph check needed something that is not cached. It never pays, so it stops."""


class RefusingLLM:
    """Stands in for the answer model in the graph check: any call is refused, never sent."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0

    def generate(self, system: str, user: str) -> LLMResult:
        self.calls += 1
        raise PaidCallRefused("an answer is not in the answer cache")


class StoredVectorEmbedder:
    """Gives each question its stored vector. A question without one is refused, never sent."""

    def __init__(self, vectors: dict[str, list[float]], model: str = EMBEDDING_MODEL) -> None:
        self.model = model
        self._vectors = vectors
        self.misses = 0

    def embed_batch(self, texts: Any) -> EmbeddingResult:
        vectors = []
        for t in texts:
            vector = self._vectors.get(text_sha256(t))
            if vector is None:
                self.misses += 1
                raise PaidCallRefused("a question vector is not stored")
            vectors.append(vector)
        return EmbeddingResult(vectors=vectors, billed_tokens=0)


def graph_key_parts(
    settings: Settings, workspace: str, graph_settings: GraphSettings
) -> dict[str, Any]:
    """The answer-cache key parts of the graph: the naive pipeline's while every new step is off.

    Any step switched on changes the label, so a changed graph can never be served row 1's
    saved answers.
    """
    parts = naive_key_parts(settings, workspace, graph_settings.k)
    label = cache_label(graph_settings)
    if label != BASELINE_LABEL:
        parts = {**parts, "pipeline": label, "steps": sorted(graph_settings.steps)}
    if "citation" in graph_settings.steps:
        v3 = graph_settings.prompt_version == ANSWER_PROMPT_VERSION_V3
        system = SYSTEM_PROMPT_V3 if v3 else SYSTEM_PROMPT_V2
        parts["prompt_version"] = ANSWER_PROMPT_VERSION_V3 if v3 else ANSWER_PROMPT_VERSION_V2
        parts["system_prompt_sha256"] = hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]
        parts["answer_schema_sha256"] = answer_schema_sha256()
    return parts


def judge_keys(
    q: EvalQuestion, text: str, abstained: bool, passages: list[str], model: str, effort: str
) -> dict[str, str]:
    """The judge-cache keys an answer has, as the harness and the judge fix made them."""
    keys: dict[str, str] = {}
    if abstained or not text.strip():
        return keys
    if not q.is_unanswerable and q.expected_answer is not None:
        keys["v1"] = cache_key(model, effort, q.question, q.expected_answer, text)
        keys["v2"] = cache_key_v2(model, effort, q.question, q.expected_answer, text)
    if passages:
        keys["f1"] = faithfulness_cache_key(model, effort, passages, text)
        keys["f2"] = faithfulness_cache_key_f2(model, effort, q.question, passages, text)
    return keys


def _chunk_ids(chunks: list[Any]) -> list[tuple[int | None, int]]:
    """(chunk id, rank) of each chunk, from model objects or score-file dicts alike."""
    return [
        (c["chunk_id"], c["rank"]) if isinstance(c, dict) else (c.chunk_id, c.rank) for c in chunks
    ]


def _chunk_rows(chunks: list[Any]) -> list[tuple[Any, ...]]:
    rows = []
    for c in chunks:
        d = c if isinstance(c, dict) else c.model_dump()
        rows.append((d["document"], list(d["pages"]), d["rank"], d["chunk_id"]))
    return rows


def compare_answers(
    results: list[QuestionResult],
    row1: dict[str, dict[str, Any]],
    old_verdicts: dict[str, dict[str, bool | None]],
    new_verdicts: dict[str, dict[str, bool | None]],
    rejudged: dict[str, dict[str, Any]],
) -> list[tuple[str, str]]:
    """Check A: every (question id, field) where the graph's run differs from row 1."""
    differences: list[tuple[str, str]] = []
    seen = {r.id for r in results}
    for missing in sorted(set(row1) - seen):
        differences.append((missing, "missing"))
    for r in results:
        old = row1.get(r.id)
        if old is None:
            differences.append((r.id, "not in row 1"))
            continue
        checks = {
            "answer_text": r.answer_text == old["answer_text"],
            "abstained": r.abstained == old["abstained"],
            "retrieved": _chunk_rows(r.retrieved) == _chunk_rows(old["retrieved"]),
            "recall": r.recall == old["recall"],
            "reciprocal_rank": r.reciprocal_rank == old["reciprocal_rank"],
            "error": r.error is None and old["error"] is None,
            "judged": r.judged == old["judged"],
            "correct_v1": old_verdicts[r.id]["correct"] == old["correct"],
            "faithful_f1": old_verdicts[r.id]["faithful"] == old["faithful"],
        }
        expected = rejudged.get(r.id)
        checks["correct_v2"] = new_verdicts[r.id]["correct"] == (
            expected["correct"] if expected else (False if old["correct"] is not None else None)
        )
        checks["supported_f2"] = new_verdicts[r.id]["faithful"] == (
            expected["supported"] if expected else None
        )
        differences.extend((r.id, name) for name, same in checks.items() if not same)
    return differences


def compare_retrieval(
    graph_chunks: dict[str, list[tuple[int | None, int]]], row1: dict[str, dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Check B: (question ids whose top k differs, those of them outside the allowed three)."""
    differing = sorted(
        qid
        for qid in set(row1) | set(graph_chunks)
        if graph_chunks.get(qid) != (_chunk_ids(row1[qid]["retrieved"]) if qid in row1 else None)
    )
    return differing, [qid for qid in differing if qid not in GRAPH_RETRIEVAL_EXCEPTIONS]


def compare_prompts(
    graph_prompts: dict[str, tuple[str, str] | None],
    old_prompts: dict[str, tuple[str, str] | None],
    same_chunks: set[str],
) -> tuple[int, list[str], list[str]]:
    """Check C: (identical count, ids that differ, ids that differ although their chunks match)."""
    identical, differing = 0, []
    for qid in sorted(set(graph_prompts) | set(old_prompts)):
        if qid in graph_prompts and qid in old_prompts and graph_prompts[qid] == old_prompts[qid]:
            identical += 1
        else:
            differing.append(qid)
    return identical, differing, [qid for qid in differing if qid in same_chunks]


def _stored_hits(
    sessions: sessionmaker[Session], workspace: str, chunks: list[dict[str, Any]]
) -> list[SearchHit]:
    """Row 1's stored chunks, read back with their text (this workspace only), in row 1's order."""
    ids = [c["chunk_id"] for c in chunks]
    with sessions() as session:
        scope_to_workspace(session, workspace)
        rows = session.execute(
            select(
                Chunk.id,
                Document.name,
                Chunk.pages,
                Chunk.text,
                Chunk.section,
                Document.source_format,
            )
            .join(
                Document,
                (Document.id == Chunk.document_id) & (Document.workspace_id == Chunk.workspace_id),
            )
            .where(Chunk.id.in_(ids), Chunk.workspace_id == workspace)
        ).all()
    by_id = {row.id: row for row in rows}
    return [
        SearchHit(
            chunk_id=c["chunk_id"],
            document=by_id[c["chunk_id"]].name,
            pages=tuple(by_id[c["chunk_id"]].pages),
            text=by_id[c["chunk_id"]].text,
            distance=0.0,  # not stored in a score file, and not part of the prompt
            rank=c["rank"],
            section=tuple(by_id[c["chunk_id"]].section or ()),
            source_format=by_id[c["chunk_id"]].source_format,
        )
        for c in chunks
        if c["chunk_id"] in by_id
    ]


@dataclass
class GraphPlan:
    """What the graph check would need, and what of it is not cached (and so would cost money)."""

    questions: int = 0
    answers_cached: int = 0
    answers_missing: list[str] | None = None
    vectors_stored: int = 0
    vectors_missing: int = 0
    judge_cached: dict[str, int] | None = None
    judge_missing: dict[str, int] | None = None

    def __post_init__(self) -> None:
        self.answers_missing = self.answers_missing or []
        self.judge_cached = self.judge_cached or dict.fromkeys(JUDGE_KINDS, 0)
        self.judge_missing = self.judge_missing or dict.fromkeys(JUDGE_KINDS, 0)

    def to_pay(self) -> int:
        assert self.answers_missing is not None and self.judge_missing is not None
        return len(self.answers_missing) + self.vectors_missing + sum(self.judge_missing.values())


def print_graph_plan(plan: GraphPlan) -> None:
    assert plan.answers_missing is not None
    assert plan.judge_cached is not None and plan.judge_missing is not None
    print(f"questions: {plan.questions}")
    print(
        f"answers: {plan.answers_cached} in the answer cache, "
        f"{len(plan.answers_missing)} would need a paid call"
    )
    print(
        f"question vectors: {plan.vectors_stored} stored, {plan.vectors_missing} would need a "
        "paid call"
    )
    for pair in (("v1", "f1"), ("v2", "f2")):
        cached = sum(plan.judge_cached[k] for k in pair)
        missing = sum(plan.judge_missing[k] for k in pair)
        print(
            f"judge {pair[0]}/{pair[1]}: {cached} verdicts in the judge cache "
            f"({plan.judge_cached[pair[0]]} + {plan.judge_cached[pair[1]]}), "
            f"{missing} would need a paid call"
        )
    if plan.answers_missing:
        print(f"answers not cached: {', '.join(plan.answers_missing)}")
    print(f"paid calls needed: {plan.to_pay()}   cost: $0.0000   cap: ${GRAPH_CAP_USD:.2f}")


def graph_run_info(
    settings: Settings,
    graph_settings: GraphSettings,
    *,
    judge_model: str,
    effort: str,
    judge_hits: int,
    answer_hits: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The judge and pipeline details of a graph check's score file: everything from the caches,
    nothing paid. They carry every field the summary printer reads."""
    judge_info = {
        "model": judge_model,
        "reasoning_effort": effort,
        "prompt_version": "v2",
        "faithfulness_prompt_version": "f2",
        "source": "judge cache only",
        "new_calls": 0,
        "cache_hits": judge_hits,
        "cost_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    pipeline_info = {
        **new_pipeline_info(settings, graph_settings.k),
        "graph_steps": sorted(graph_settings.steps),
        "cache_label": cache_label(graph_settings),
        "cache_hits": answer_hits,
        "spent_this_run_usd": 0.0,
    }
    return judge_info, pipeline_info


class _GraphRun:
    """The graph and its cache wrapper for one workspace."""

    def __init__(
        self,
        *,
        workspace: str,
        settings: Settings,
        sessions: sessionmaker[Session],
        answers: AnswerCache,
        vectors: dict[str, list[float]],
        graph_settings: GraphSettings,
    ) -> None:
        self.workspace = workspace
        self.llm = RefusingLLM(settings.answer_model)
        self.embedder = StoredVectorEmbedder(vectors)
        self.graph = GraphPipeline(
            session_factory=sessions,
            workspace_id=workspace,
            embedder=self.embedder,
            llm=self.llm,
            settings=graph_settings,
        )
        self.cached = CachedPipeline(
            self.graph,
            answers,
            key_parts=graph_key_parts(settings, workspace, graph_settings),
            fingerprint=corpus_fingerprint(sessions, workspace, graph_settings.embedding_model),
            session_factory=sessions,
            workspace_id=workspace,
            max_spend_usd=GRAPH_CAP_USD,
            read_only=True,  # this check never saves an answer
        )


def run_graph_check(
    questions: list[EvalQuestion],
    *,
    k: int,
    out_dir: Path,
    compare_to: Path,
    rejudged_file: Path,
    dry_run: bool,
) -> int:
    """The baseline as a graph. Returns 0 if every check passes (or a dry run finds nothing to
    pay)."""
    settings = get_settings()
    sessions = make_session_factory(make_engine())
    datasets = list(dict.fromkeys(q.dataset for q in questions))
    problem = check_workspaces(sessions, datasets)
    if problem:
        print(problem)
        return 2
    row1_report = json.loads(compare_to.read_text(encoding="utf-8"))
    row1 = {r["id"]: r for r in row1_report["results"]}
    judge_model = row1_report["run"]["judge"]["model"]
    effort = row1_report["run"]["judge"]["reasoning_effort"]
    graph_settings = GraphSettings(k=k)
    answers = AnswerCache(out_dir / "answer_cache.jsonl")
    verdicts = JudgeCache(out_dir / "judge_cache.jsonl")

    plan = GraphPlan(questions=len(questions))
    runs: dict[str, _GraphRun] = {}
    vector_plans = plan_question_vectors(questions, EmbeddingCache(sessions), TiktokenEncoder())
    for vp in vector_plans:
        plan.vectors_missing += vp.missing
        plan.vectors_stored += len(vp.questions) - vp.missing
        runs[vp.workspace] = _GraphRun(
            workspace=vp.workspace,
            settings=settings,
            sessions=sessions,
            answers=answers,
            vectors={h: found[0] for h, found in vp.plan.found.items()},
            graph_settings=graph_settings,
        )

    # The plan: every answer is looked up (a cached one is reloaded, free; a missing one is
    # refused), then every verdict it would need.
    assert plan.answers_missing is not None
    assert plan.judge_cached is not None and plan.judge_missing is not None
    for q in questions:
        run = runs[WORKSPACES[q.dataset]]
        try:
            answer = run.cached.answer(q.question)
        except PaidCallRefused:
            plan.answers_missing.append(q.id)
            continue
        plan.answers_cached += 1
        passages = [c.text for c in answer.chunks if c.text]
        for kind, key in judge_keys(
            q, answer.text, answer.abstained, passages, judge_model, effort
        ).items():
            if verdicts.get(key) is None:
                plan.judge_missing[kind] += 1
            else:
                plan.judge_cached[kind] += 1
    paid_calls = sum(r.llm.calls for r in runs.values())
    for run in runs.values():  # the plan's lookups are not part of the run's own count
        run.cached.cache_hits = 0
    print("graph check" + (", dry run" if dry_run else "") + ": nothing is sent to any model")
    print_graph_plan(plan)
    if plan.to_pay() or paid_calls:
        print("stopped: this check never pays; nothing was sent and no file was written")
        return 2
    if dry_run:
        print("dry run: nothing was sent and no file was written")
        return 0

    started = datetime.now(UTC)
    rejudged = json.loads(rejudged_file.read_text(encoding="utf-8"))["verdicts"]
    by_id = {q.id: q for q in questions}

    # Check A: the full harness, every answer from the answer cache, verdicts from the judge cache.
    results: list[QuestionResult] = []
    for dataset in datasets:
        group = [q for q in questions if q.dataset == dataset]
        results.extend(evaluate(runs[WORKSPACES[dataset]].cached, group, k, None))
    old_verdicts: dict[str, dict[str, bool | None]] = {}
    new_verdicts: dict[str, dict[str, bool | None]] = {}
    judge_hits = 0
    for r in results:
        q = by_id[r.id]
        passages = [c.text for c in r.retrieved if c.text]
        keys = judge_keys(q, r.answer_text, r.abstained, passages, judge_model, effort)
        found = {kind: verdicts.get(key) for kind, key in keys.items()}
        judge_hits += sum(v is not None for v in found.values())
        answerable = not q.is_unanswerable and q.expected_answer is not None

        def verdict(kind: str, found: dict[str, Any] = found, answerable: bool = answerable) -> Any:
            if kind in found:
                return found[kind].correct
            return False if kind in ("v1", "v2") and answerable else None

        old_verdicts[r.id] = {"correct": verdict("v1"), "faithful": verdict("f1")}
        new_verdicts[r.id] = {"correct": verdict("v2"), "faithful": verdict("f2")}
        # The score file carries the judge every row is now compared with: v2 and f2.
        r.judged = "v2" in found
        r.correct = new_verdicts[r.id]["correct"]
        r.judge_reason = found["v2"].reason if "v2" in found else None
        r.faithful = new_verdicts[r.id]["faithful"]
        r.faithfulness_reason = found["f2"].reason if "f2" in found else None
    differences_a = compare_answers(results, row1, old_verdicts, new_verdicts, rejudged)

    # Check B: the embed and retrieve steps run for real, from the stored question vectors.
    graph_hits: dict[str, list[SearchHit]] = {}
    for q in questions:
        graph_hits[q.id] = runs[WORKSPACES[q.dataset]].graph.retrieve(q.question)
    differing_b, unexpected_b = compare_retrieval(
        {qid: _chunk_ids(as_retrieved(h)) for qid, h in graph_hits.items()}, row1
    )

    # Check C: the prompt the graph would send against the one the old pipeline builds from row
    # 1's stored chunks (both are compared in memory and never saved or printed).
    graph_prompts: dict[str, tuple[str, str] | None] = {}
    old_prompts: dict[str, tuple[str, str] | None] = {}
    for q in questions:
        run = runs[WORKSPACES[q.dataset]]
        graph_prompts[q.id] = run.graph.prompt_for(q.question, graph_hits[q.id])
        stored = _stored_hits(sessions, run.workspace, row1[q.id]["retrieved"])
        old_prompts[q.id] = build_prompt(q.question, stored) if stored else None
    identical_c, differing_c, unexpected_c = compare_prompts(
        graph_prompts, old_prompts, set(by_id) - set(differing_b)
    )

    refused = sum(r.abstained for r in results if r.is_unanswerable)
    unanswerable = sum(r.is_unanswerable for r in results)
    answerable_idk = sum(r.abstained for r in results if not r.is_unanswerable)
    passed = not differences_a and not unexpected_b and not unexpected_c
    check = {
        "passed": passed,
        "compared_with": compare_to.name,
        "check_a": {
            "questions": len(results),
            "differences": [list(d) for d in differences_a],
            "answers_from_cache": sum(r.cached.cache_hits for r in runs.values()),
            "unanswerable_refused": f"{refused} of {unanswerable}",
            "answerable_i_dont_know": answerable_idk,
        },
        "check_b": {
            "same_top_k": len(questions) - len(differing_b),
            "differing": differing_b,
            "allowed": sorted(GRAPH_RETRIEVAL_EXCEPTIONS),
            "unexpected": unexpected_b,
        },
        "check_c": {
            "identical_prompts": identical_c,
            "differing": differing_c,
            "unexpected": unexpected_c,
        },
        "paid_calls": sum(r.llm.calls for r in runs.values()),
    }
    print(f"check A: {len(differences_a)} differences over {len(results)} questions")
    for qid, name in differences_a:
        print(f"  {qid}: {name}")
    print(
        f"check B: {check['check_b']['same_top_k']} of {len(questions)} same top {k}; differing: "
        f"{', '.join(differing_b) or 'none'}; outside the allowed three: "
        f"{', '.join(unexpected_b) or 'none'}"
    )
    print(
        f"check C: {identical_c} of {len(questions)} prompts identical; differing: "
        f"{', '.join(differing_c) or 'none'}; differing although the chunks match: "
        f"{', '.join(unexpected_c) or 'none'}"
    )
    print(f"unanswerable refused: {refused} of {unanswerable}; paid calls: {check['paid_calls']}")
    judge_info, pipeline_info = graph_run_info(
        settings,
        graph_settings,
        judge_model=judge_model,
        effort=effort,
        judge_hits=judge_hits,
        answer_hits=check["check_a"]["answers_from_cache"],
    )
    report = build_report(
        results,
        pipeline_name="graph",
        datasets=datasets,
        k=k,
        judge_info=judge_info,
        started=started,
        pipeline_info=pipeline_info,
        diagnostics={"graph_check": check},
    )
    write_report(report, out_dir, started, datasets, "graph")
    print("graph check: " + ("PASSED" if passed else "FAILED"))
    return 0 if passed else 1


# --- row 10: answers with citations ------------------------------------------------------------
#
# The graph with the citation step on (prompt v2, structured output), judged with v2/f2. Settings,
# rule and caps are in eval/notes/answers.md, "Row 10: settings fixed before any call". Two stages,
# each with its own cap covering answers and judge together, kept in a spend file across reruns:
# the pilot (the golden questions) and the full run (all 197, reusing the pilot's answers and
# verdicts from the caches). Without --yes a stage only shows what it would send and cost.

ROW10_STAGES: dict[str, tuple[str, ...]] = {
    "pilot": ("golden",),
    "full": ("golden", "financebench"),
}
ROW10_CAPS_USD = {"pilot": 0.35, "full": 1.50}
ROW10_SPEND_NAME = "row10_spend.json"

# The row 12 control: row 10's pipeline with the top 10 passages instead of 5. Its settings,
# rule and caps are in eval/notes/answers.md, "Row 12 control: ten passages, settings fixed before
# any call". Its stages are row 10's, with their own caps and spend file.
ROW12C_K = 10
ROW12C_CAPS_USD = {"pilot": 0.65, "full": 2.00}
ROW12C_SPEND_NAME = "row12_control_spend.json"


@dataclass(frozen=True)
class CitedRow:
    """A row run through the graph with citations, in a pilot and a full stage."""

    title: str
    k: int
    caps_usd: dict[str, float]
    spend_name: str


ROW10 = CitedRow("row 10 (answers with citations)", TOP_K, ROW10_CAPS_USD, ROW10_SPEND_NAME)
ROW12_CONTROL = CitedRow(
    "row 12 control (ten passages)", ROW12C_K, ROW12C_CAPS_USD, ROW12C_SPEND_NAME
)
CITED_ROWS = {row.k: row for row in (ROW10, ROW12_CONTROL)}
ROW10_JUDGE_MODEL = "gpt-6-luna"
ROW10_JUDGE_EFFORT = "none"
JUDGE_OUTPUT_TOKENS_LOW = 50  # as in the judge fix's estimates
# The longest answer prompt v2 allows (600 tokens at about 4 characters each): what a judge
# prompt is estimated with before the answer exists.
WORST_ANSWER_TEXT = "x" * (MAX_ANSWER_TOKENS * 4)


def answer_schema_sha256() -> str:
    text = json.dumps(ANSWER_SCHEMA, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class CappedAnswerLLM:
    """The answer model with the stage cap checked before every call against the call's worst
    case: its input tokens and the full 600 output tokens."""

    def __init__(
        self, inner: StructuredLLM, encoder: Encoder, *, cap_usd: float, spent_before: float
    ) -> None:
        self.model = inner.model
        self._inner = inner
        self._encoder = encoder
        self.cap_usd = cap_usd
        self.spent_before = spent_before
        self.spent = 0.0  # billed in this run
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def _check(self, system: str, user: str) -> None:
        tokens = len(self._encoder.encode(system)) + len(self._encoder.encode(user))
        worst = llm_cost_usd(self.model, tokens, MAX_ANSWER_TOKENS)
        if worst is None:
            raise BudgetExceeded(f"no known price for {self.model}, so the cap cannot be enforced")
        if self.spent_before + self.spent + worst > self.cap_usd:
            raise BudgetExceeded(
                f"the next answer could take this stage past its ${self.cap_usd:.2f} cap"
            )

    def _count(self, result: LLMResult) -> LLMResult:
        self.calls += 1
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.spent += llm_cost_usd(self.model, result.input_tokens, result.output_tokens) or 0.0
        return result

    def generate(self, system: str, user: str) -> LLMResult:
        self._check(system, user)
        return self._count(self._inner.generate(system, user))

    def generate_json(self, system: str, user: str, schema: dict[str, Any], name: str) -> LLMResult:
        self._check(system, user)
        return self._count(self._inner.generate_json(system, user, schema, name))


class DryRunCitedLLM(DryRunLLM):
    """--dry-run for row 10: counts the prompt tokens, sends nothing, replies "I don't know"."""

    def generate_json(self, system: str, user: str, schema: dict[str, Any], name: str) -> LLMResult:
        result = self.generate(system, user)
        reply = json.dumps({"answer": ABSTAIN_REPLY, "claims": []})
        return LLMResult(text=reply, input_tokens=result.input_tokens, output_tokens=0)


def read_row10_spend(out_dir: Path, row: CitedRow = ROW10) -> dict[str, Any]:
    path = out_dir / row.spend_name
    if not path.exists():
        return {"caps_usd": row.caps_usd, "entries": []}
    return json.loads(path.read_text(encoding="utf-8"))


def row10_spent(out_dir: Path, stage: str, row: CitedRow = ROW10) -> float:
    """What this stage has already spent, over every earlier run of it."""
    entries = read_row10_spend(out_dir, row)["entries"]
    return sum(e["cost_usd"] for e in entries if e["stage"] == stage)


def record_row10_spend(out_dir: Path, entry: dict[str, Any], row: CitedRow = ROW10) -> None:
    ledger = read_row10_spend(out_dir, row)
    ledger["entries"].append(entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / row.spend_name).write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")


def row10_baseline(row10_file: Path) -> dict[str, tuple[bool, bool]]:
    """Row 10's full run, per answerable question: (correct and supported, correct)."""
    results = json.loads(row10_file.read_text(encoding="utf-8"))["results"]
    baseline = {}
    for data in results:
        r = QuestionResult.model_validate(data)
        if not r.is_unanswerable:
            correct = r.correct is True and not r.parse_failed
            baseline[r.id] = (is_correct_and_supported(r), correct)
    return baseline


def row10_baseline_cs(row1_file: Path, rejudged_file: Path) -> dict[str, bool]:
    """Row 1 judged with v2/f2, per answerable question: correct and supported."""
    row1 = json.loads(row1_file.read_text(encoding="utf-8"))["results"]
    rejudged = json.loads(rejudged_file.read_text(encoding="utf-8"))["verdicts"]
    baseline = {}
    for r in row1:
        if r["is_unanswerable"]:
            continue
        verdict = rejudged.get(r["id"])
        baseline[r["id"]] = bool(verdict and verdict["correct"] and verdict["supported"])
    return baseline


def _judge_sendable(r: QuestionResult) -> bool:
    """Only a real answer is ever sent to the judge: never "I don't know", never a parse failure."""
    return not r.abstained and not r.parse_failed and bool(r.answer_text.strip())


def judge_cited(
    results: list[QuestionResult], questions: Mapping[str, EvalQuestion], judge: RevisedJudge
) -> None:
    """Fill in the v2/f2 verdicts. A parse failure counts as not correct and not supported."""
    for r in results:
        q = questions[r.id]
        answerable = not q.is_unanswerable and q.expected_answer is not None
        if r.parse_failed:
            r.judged, r.correct, r.faithful = False, (False if answerable else None), False
            continue
        if not _judge_sendable(r):
            r.judged, r.correct = False, (False if answerable else None)
            continue
        if answerable:
            assert q.expected_answer is not None
            verdict = judge.grade(q.question, q.expected_answer, r.answer_text)
            r.judged, r.correct, r.judge_reason = True, verdict.correct, verdict.reason
        passages = [c.text for c in r.retrieved if c.text]
        if passages:
            checked = judge.check_faithfulness(q.question, passages, r.answer_text)
            r.faithful, r.faithfulness_reason = checked.correct, checked.reason


@dataclass
class Row10Plan:
    """What a stage would send and cost. Counts only."""

    questions: dict[str, int]
    answers_cached: dict[str, int]
    answers_to_pay: dict[str, int]
    answer_input_tokens: dict[str, int]
    vectors_missing: int
    judge_cached: int
    judge_calls: int  # at most: every answer to pay is assumed to be judged
    judge_input_tokens: int

    def answer_cost(self, model: str) -> tuple[float, float]:
        calls, tokens = sum(self.answers_to_pay.values()), sum(self.answer_input_tokens.values())
        low = llm_cost_usd(model, tokens, calls * ANSWER_TOKENS_LOW) or 0.0
        high = llm_cost_usd(model, tokens, calls * MAX_ANSWER_TOKENS) or 0.0
        return low, high

    def judge_cost(self) -> tuple[float, float]:
        low = llm_cost_usd(
            ROW10_JUDGE_MODEL, self.judge_input_tokens, self.judge_calls * JUDGE_OUTPUT_TOKENS_LOW
        )
        high = llm_cost_usd(
            ROW10_JUDGE_MODEL, self.judge_input_tokens, self.judge_calls * MAX_ANSWER_TOKENS
        )
        return low or 0.0, high or 0.0


def _judge_plan(
    q: EvalQuestion, answer: Answer, cached_answer: bool, verdicts: JudgeCache
) -> tuple[int, int, int]:
    """(verdicts cached, calls to pay, their input tokens) for one answer."""
    passages = [c.text for c in answer.chunks if c.text]
    answerable = not q.is_unanswerable and q.expected_answer is not None
    if cached_answer:  # a real answer: look its verdicts up
        if answer.abstained or answer.parse_failed or not answer.text.strip():
            return 0, 0, 0
        text = answer.text
    else:  # not answered yet: assume the worst, a full-length answer that is judged
        text = WORST_ANSWER_TEXT
    cached = calls = tokens = 0
    wanted = []
    if answerable:
        assert q.expected_answer is not None
        key = cache_key_v2(
            ROW10_JUDGE_MODEL, ROW10_JUDGE_EFFORT, q.question, q.expected_answer, text
        )
        wanted.append((key, build_judge_prompt_v2(q.question, q.expected_answer, text)))
    if passages:
        key = faithfulness_cache_key_f2(
            ROW10_JUDGE_MODEL, ROW10_JUDGE_EFFORT, q.question, passages, text
        )
        wanted.append((key, build_faithfulness_prompt_f2(q.question, passages, text)))
    for key, (system, user) in wanted:
        if cached_answer and verdicts.get(key) is not None:
            cached += 1
        else:
            calls += 1
            tokens += estimate_tokens(system) + estimate_tokens(user)
    return cached, calls, tokens


class _CitedRun:
    """The graph with the citation step and its cache wrapper, for one workspace."""

    def __init__(
        self,
        *,
        workspace: str,
        settings: Settings,
        sessions: sessionmaker[Session],
        answers: AnswerCache,
        vectors: dict[str, list[float]],
        llm: Any,
        read_only: bool,
        cap_usd: float,
        k: int = TOP_K,
    ) -> None:
        graph_settings = GraphSettings(k=k, steps=frozenset({"citation"}))
        self.graph = GraphPipeline(
            session_factory=sessions,
            workspace_id=workspace,
            embedder=StoredVectorEmbedder(vectors),
            llm=llm,
            settings=graph_settings,
        )
        self.cached = CachedPipeline(
            self.graph,
            answers,
            key_parts=graph_key_parts(settings, workspace, graph_settings),
            fingerprint=corpus_fingerprint(sessions, workspace, graph_settings.embedding_model),
            session_factory=sessions,
            workspace_id=workspace,
            max_spend_usd=cap_usd,
            read_only=read_only,
        )


def print_row10_plan(
    stage: str, plan: Row10Plan, model: str, spent: float, cap: float, row: CitedRow = ROW10
) -> None:
    n = sum(plan.questions.values())
    print(f"{row.title}, stage {stage}: {n} questions, {row.k} passages each")
    for dataset in plan.questions:
        print(
            f"  {dataset}: {plan.questions[dataset]} questions, {plan.answers_cached[dataset]} "
            f"answers in the cache, {plan.answers_to_pay[dataset]} to pay, "
            f"{plan.answer_input_tokens[dataset]:,} input tokens"
        )
    a_low, a_high = plan.answer_cost(model)
    j_low, j_high = plan.judge_cost()
    print(f"answers ({model}): ${a_low:.4f} to ${a_high:.4f}")
    print(
        f"judge ({ROW10_JUDGE_MODEL}, v2/f2): {plan.judge_cached} verdicts in the cache; at most "
        f"{plan.judge_calls} calls to pay, about {plan.judge_input_tokens:,} input tokens: "
        f"${j_low:.4f} to ${j_high:.4f}"
    )
    print(
        f"stage total: ${a_low + j_low:.4f} to ${a_high + j_high:.4f}; spent on this stage so "
        f"far ${spent:.4f}; cap ${cap:.2f}"
    )
    if plan.vectors_missing:
        print(f"question vectors not stored: {plan.vectors_missing} (this run never embeds)")


def control_recall(
    results: list[QuestionResult], questions: Mapping[str, EvalQuestion], k: int
) -> dict[str, float | None]:
    """Reported only: recall@5 and recall@k of the passages shown, over the answerable questions."""
    answerable = [r for r in results if not r.is_unanswerable]

    def mean_at(cut: int) -> float | None:
        values = [
            recall_at_k(r.document, questions[r.id].pages, r.retrieved, cut) for r in answerable
        ]
        return round(sum(values) / len(values), 4) if values else None

    return {"n": len(answerable), "recall@5": mean_at(TOP_K), f"recall@{k}": mean_at(k)}


def run_cited(
    stage: str,
    *,
    k: int,
    out_dir: Path,
    yes: bool,
    dry_run: bool,
    compare_to: Path,
    rejudged_file: Path,
    row10_file: Path = ROW10_SCORE_FILE,
) -> int:
    """Row 10 (k 5) or the row 12 control (k 10), one stage. Returns 0 when the stage finished
    (or the dry run found no problem)."""
    row = CITED_ROWS.get(k)
    if row is None:
        print("row 10 uses row 1's k of 5, and the row 12 control a k of 10")
        return 2
    control = row is ROW12_CONTROL
    baseline: dict[str, tuple[bool, bool]] | None = None
    if control and stage == "full":  # read before any call: the rule needs it at the end
        baseline = row10_baseline(row10_file)
    settings = get_settings()
    datasets = list(ROW10_STAGES[stage])
    questions = [q for q in load_datasets(list(DATASET_FILES)) if q.dataset in datasets]
    by_id = {q.id: q for q in questions}
    sessions = make_session_factory(make_engine())
    problem = check_workspaces(sessions, datasets)
    if problem:
        print(problem)
        return 2
    cap = row.caps_usd[stage]
    spent_before = row10_spent(out_dir, stage, row)
    answers = AnswerCache(out_dir / "answer_cache.jsonl")
    verdicts = JudgeCache(out_dir / "judge_cache.jsonl")
    vector_plans = {
        p.workspace: p
        for p in plan_question_vectors(questions, EmbeddingCache(sessions), TiktokenEncoder())
    }
    vectors = {
        ws: {h: found[0] for h, found in p.plan.found.items()} for ws, p in vector_plans.items()
    }

    # The plan: a dry pass through the graph (cached answers are reloaded, the others go to a
    # stand-in that counts tokens and sends nothing).
    dry = DryRunCitedLLM(settings.answer_model, TiktokenEncoder())
    plan = Row10Plan(
        questions={d: 0 for d in datasets},
        answers_cached={d: 0 for d in datasets},
        answers_to_pay={d: 0 for d in datasets},
        answer_input_tokens={d: 0 for d in datasets},
        vectors_missing=sum(p.missing for p in vector_plans.values()),
        judge_cached=0,
        judge_calls=0,
        judge_input_tokens=0,
    )
    for dataset in datasets:
        workspace = WORKSPACES[dataset]
        run = _CitedRun(
            workspace=workspace,
            settings=settings,
            sessions=sessions,
            answers=answers,
            vectors=vectors[workspace],
            llm=dry,
            read_only=True,
            cap_usd=float("inf"),
            k=k,
        )
        for q in (q for q in questions if q.dataset == dataset):
            plan.questions[dataset] += 1
            before = (dry.calls, dry.input_tokens)
            try:
                answer = run.cached.answer(q.question)
            except PaidCallRefused:  # its question vector is not stored
                continue
            paid = dry.calls > before[0]
            if paid:
                plan.answers_to_pay[dataset] += 1
                plan.answer_input_tokens[dataset] += dry.input_tokens - before[1]
            else:
                plan.answers_cached[dataset] += 1
            cached, calls, tokens = _judge_plan(q, answer, not paid, verdicts)
            plan.judge_cached += cached
            plan.judge_calls += calls
            plan.judge_input_tokens += tokens
    print_row10_plan(stage, plan, settings.answer_model, spent_before, cap, row)
    if plan.vectors_missing:
        print("stopped: every question vector must be stored first; nothing was sent")
        return 2
    if dry_run or not yes:
        print("nothing was sent and no file was written" + ("" if dry_run else "; add --yes"))
        return 0 if dry_run else 2
    if settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set in .env")
        return 2

    # The paid run: answers first (each checked against the cap), then the judge.
    started = datetime.now(UTC)
    llm = CappedAnswerLLM(
        OpenAILLM(
            settings.openai_api_key,
            settings.answer_model,
            settings.answer_reasoning_effort,
            max_retries=0,  # a failed call stops the run; it is never sent again
        ),
        TiktokenEncoder(),
        cap_usd=cap,
        spent_before=spent_before,
    )
    usage = JudgeUsage()
    judge: RevisedJudge | None = None
    runs: dict[str, _CitedRun] = {}
    outcome = 0
    results: list[QuestionResult] = []
    try:
        for dataset in datasets:
            workspace = WORKSPACES[dataset]
            runs[dataset] = _CitedRun(
                workspace=workspace,
                settings=settings,
                sessions=sessions,
                answers=answers,
                vectors=vectors[workspace],
                llm=llm,
                read_only=False,
                cap_usd=cap,
                k=k,
            )
            group = [q for q in questions if q.dataset == dataset]
            results.extend(evaluate(runs[dataset].cached, group, k, None, stop_on_error=True))
        judge = RevisedJudge(
            ROW10_JUDGE_MODEL,
            ROW10_JUDGE_EFFORT,
            make_openai_invoke(
                ROW10_JUDGE_MODEL, ROW10_JUDGE_EFFORT, settings.openai_api_key, usage, max_retries=0
            ),
            usage,
            verdicts,
            cap_usd=cap,
            spent_before=spent_before + llm.spent,
        )
        judge_cited(results, by_id, judge)
    except (BudgetExceeded, DollarCapReached) as exc:
        print(f"stopped: {exc}; answers and verdicts so far are saved, so a rerun continues")
        outcome = 2
    except JudgeError as exc:
        print(f"stopped: judge error: {exc}; nothing was retried")
        outcome = 2
    except LLMError as exc:
        print(f"stopped: answer model error: {exc}; nothing was retried")
        outcome = 2
    finally:  # money spent is recorded even when the run stops part-way
        judge_spent = (judge.spent_usd() - judge.spent_before) if judge is not None else 0.0
        record_row10_spend(
            out_dir,
            {
                "stage": stage,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "answer_calls": llm.calls,
                "answer_input_tokens": llm.input_tokens,
                "answer_output_tokens": llm.output_tokens,
                "answer_cost_usd": round(llm.spent, 6),
                "judge_calls": judge.calls if judge is not None else 0,
                "judge_cache_hits": judge.cache_hits if judge is not None else 0,
                "judge_input_tokens": usage.input_tokens,
                "judge_output_tokens": usage.output_tokens,
                "judge_cost_usd": round(judge_spent, 6),
                "cost_usd": round(llm.spent + judge_spent, 6),
            },
            row,
        )
    if outcome:
        print("no score file was written")
        return outcome

    assert judge is not None
    judge_spent = judge.spent_usd() - judge.spent_before
    scores = row_scores(results)
    citing = citation_summary(results)
    row10: dict[str, Any] = {
        "stage": stage,
        "cap_usd": cap,
        "spent_before_usd": round(spent_before, 6),
        "spent_this_run_usd": round(llm.spent + judge_spent, 6),
        "scores": scores,
        "citations": citing,
    }
    if control:
        row10["passages"] = {"answer_model": k, "judge_support": k, "row10": TOP_K}
        row10["cites_rank_6_to_10"] = answers_citing_ranks(results, TOP_K + 1, k)
        row10["recall"] = control_recall(results, by_id, k)
        if stage == "full":
            assert baseline is not None
            summary = summarize(results)
            row10["rule"] = row12_control_rules(
                results,
                baseline,
                mean_cost_usd=summary["mean_cost_usd_per_question"],
                mean_latency_s=summary["mean_latency_seconds"],
            )
        else:
            row10["pilot_breaks"] = row12_control_pilot_breaks(scores)
    elif stage == "full":
        row10["rule"] = row10_rules(results, row10_baseline_cs(compare_to, rejudged_file))
    judge_info = {
        "model": ROW10_JUDGE_MODEL,
        "reasoning_effort": ROW10_JUDGE_EFFORT,
        "prompt_version": "v2",
        "faithfulness_prompt_version": "f2",
        "new_calls": judge.calls,
        "cache_hits": judge.cache_hits,
        "cost_usd": round(judge_spent, 6),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }
    pipeline_info = {
        **new_pipeline_info(settings, k),
        "graph_steps": ["citation"],
        "cache_label": cache_label(GraphSettings(k=k, steps=frozenset({"citation"}))),
        "prompt_version": ANSWER_PROMPT_VERSION_V2,
        "cache_hits": sum(r.cached.cache_hits for r in runs.values()),
        "cache_misses": sum(r.cached.cache_misses for r in runs.values()),
        "spent_this_run_usd": round(llm.spent, 6),
        "reported_cost_usd": round(sum(r.cached.cost_so_far() or 0.0 for r in runs.values()), 6),
    }
    name = f"graph-citation-{stage}" if not control else f"graph-citation-k{k}-{stage}"
    report = build_report(
        results,
        pipeline_name=name,
        datasets=datasets,
        k=k,
        judge_info=judge_info,
        started=started,
        pipeline_info=pipeline_info,
        diagnostics={"row12_control" if control else "row10": row10},
    )
    write_report(report, out_dir, started, datasets, name)
    print(
        f"{row.title.split(' (')[0]} {stage}: CS {scores['cs']} of {scores['answerable']}, "
        f"U {scores['u']}, correct {scores['correct']}, golden "
        f"correct {scores['golden_correct']} of {scores['golden_answerable']}, unanswerable "
        f"refused {scores['unanswerable_refused']} of {scores['unanswerable']}, parse failures "
        f"{scores['parse_failures']}, valid citations {citing['valid']} of {citing['citations']}"
    )
    print(
        f"numbers in claims (reported only): {citing['numbers_found_in_cited_passage']} of "
        f"{citing['numbers']} found in the cited passage"
    )
    if control:
        print(
            f"support (faithfulness, U, CS) was judged against the {k} passages shown here, "
            f"and against {TOP_K} in row 10"
        )
        ranks = row10["cites_rank_6_to_10"]
        rec = row10["recall"]
        print(
            f"reported only: {ranks['citing']} of {ranks['answers_given']} answers cite a passage "
            f"ranked 6 to {k}; recall@5 {rec['recall@5']}, recall@{k} {rec[f'recall@{k}']}"
        )
        if "pilot_breaks" in row10:
            broken = row10["pilot_breaks"]
            print(
                "pilot: "
                + (
                    "the row cannot pass, it already breaks: " + ", ".join(broken)
                    if broken
                    else "no rule of the pilot is broken"
                )
            )
    if "rule" in row10:
        rule = row10["rule"]
        failing = [name for name, ok in rule["checks"].items() if not ok]
        held = f"all {len(rule['checks'])} hold"
        print(
            f"keep rule: {held if rule['kept'] else 'fails: ' + ', '.join(failing)}; "
            f"CS change {rule['cs_change']['mean']:+.4f} "
            f"(95% interval {rule['cs_change']['low']:+.4f} to {rule['cs_change']['high']:+.4f})"
        )
        if "correct_change" in rule:
            c = rule["correct_change"]
            print(
                f"correct change (reported only) {c['mean']:+.4f} "
                f"(95% interval {c['low']:+.4f} to {c['high']:+.4f})"
            )
    print(
        f"spent this run ${llm.spent + judge_spent:.4f}; this stage in all "
        f"${spent_before + llm.spent + judge_spent:.4f} of ${cap:.2f}"
    )
    return 0


# --- the score file --------------------------------------------------------------------------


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


def _total_spent(
    pipeline_info: dict[str, Any] | None, judge_info: dict[str, Any] | None
) -> float | None:
    """Answers plus judging paid for in this run. None if either part is unknown."""
    parts = [
        pipeline_info.get("spent_this_run_usd") if pipeline_info else 0.0,
        (judge_info.get("cost_usd") if "cost_usd" in judge_info else 0.0) if judge_info else 0.0,
    ]
    if any(p is None for p in parts):
        return None
    return round(sum(parts), 6)


def build_report(
    results: list[QuestionResult],
    *,
    pipeline_name: str,
    datasets: list[str],
    k: int,
    judge_info: dict[str, Any] | None,
    started: datetime,
    pipeline_info: dict[str, Any] | None = None,
    limit: int | None = None,
    retrieval_only: bool = False,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the score file content. ``judge_info`` is None when the judge was off."""
    judge = (
        {"enabled": False, "model": None} if judge_info is None else {"enabled": True, **judge_info}
    )
    run: dict[str, Any] = {
        "started_at": started.isoformat(timespec="seconds"),
        "pipeline": pipeline_name,
        "datasets": datasets,
        "k": k,
        "limit_per_dataset": limit,
        "retrieval_only": retrieval_only,
        "judge": judge,
        "git": git_info(),
    }
    if pipeline_info is not None:
        run["pipeline_details"] = pipeline_info
    run["spent_this_run_usd"] = _total_spent(pipeline_info, judge_info)

    report = {
        "run": run,
        "summary": summarize(results),
        "by_dataset": summarize_by(results, lambda r: r.dataset),
        "by_type": summarize_by(results, lambda r: r.type),
        "by_document": summarize_by(results, lambda r: r.document),
        "results": [r.model_dump() for r in results],
    }
    if retrieval_only:  # nothing was answered, so there is no abstention or correctness score
        sections = ("by_dataset", "by_type", "by_document")
        groups = [report["summary"], *(g for s in sections for g in report[s].values())]
        for group in groups:
            group.update(dict.fromkeys(ANSWER_SCORES))
    if diagnostics:  # scores that explain a row but are not a row (for example keyword-only)
        report["diagnostics"] = diagnostics
    return report


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_summary(report: dict[str, Any], out_path: Path) -> None:
    """Print counts and scores only."""
    run, summary = report["run"], report["summary"]
    judge = run["judge"]["model"] if run["judge"]["enabled"] else "off"
    limit = f"  limit={run['limit_per_dataset']}/dataset" if run.get("limit_per_dataset") else ""
    print(
        f"pipeline={run['pipeline']}  datasets={','.join(run['datasets'])}  "
        f"k={run['k']}  judge={judge}{limit}"
    )
    print(
        f"questions: {summary['n_questions']} "
        f"({summary['n_answerable']} answerable, {summary['n_unanswerable']} unanswerable, "
        f"{summary['n_errors']} errors)"
    )
    print(f"recall@{run['k']}: {_fmt(summary['recall_at_k'])}   MRR: {_fmt(summary['mrr'])}")
    retrieval = run.get("pipeline_details", {}).get("retrieval")
    if retrieval == "hybrid":
        print("retrieval: hybrid (vector list + keyword list, reciprocal rank fusion)")
    elif retrieval == "rerank":
        print(
            f"retrieval: rerank (top {reranking.CANDIDATES} vector candidates, "
            f"{reranking.MODEL_NAME}, on the CPU)"
        )
    if run.get("retrieval_only"):
        print_retrieval_only_summary(report, out_path)
        return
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
        if run["judge"].get("cost_usd") is not None:
            print(
                f"judge spent this run: ${run['judge']['cost_usd']:.4f} "
                f"({run['judge']['input_tokens']:,} input and "
                f"{run['judge']['output_tokens']:,} output tokens billed)"
            )
    if summary["total_cost_usd"] is not None:
        print(
            f"pipeline cost: ${summary['total_cost_usd']:.4f} in total, "
            f"${summary['mean_cost_usd_per_question']:.4f} per question   "
            f"mean latency: {_fmt(summary['mean_latency_seconds'])}s"
        )
    details = run.get("pipeline_details")
    if details:
        print(
            f"answers: {details['cache_hits']} reused from the cache, "
            f"{details['cache_misses']} generated now; "
            f"spent this run: ${details['spent_this_run_usd']:.4f}"
        )
    if run.get("spent_this_run_usd") is not None and details and run["judge"]["enabled"]:
        print(f"total spent this run, answers and judge: ${run['spent_this_run_usd']:.4f}")
    for name, group in report["by_dataset"].items():
        print(
            f"  {name}: n={group['n_questions']}  recall={_fmt(group['recall_at_k'])}  "
            f"mrr={_fmt(group['mrr'])}  abstain={_fmt(group['abstain_rate_on_unanswerable'])}"
        )
    print(f"score file: {out_path}")


def print_retrieval_only_summary(report: dict[str, Any], out_path: Path) -> None:
    """The rest of a retrieval-only summary: no answers were given, so no answer scores."""
    details = report["run"]["pipeline_details"]
    print("retrieval only: no answer model, no judge")
    print(f"embedding model: {details['embedding_model']}")
    print(
        f"question vectors: {details['question_vectors_stored_before']} already stored, "
        f"{details['question_vectors_embedded_now']} embedded now; "
        f"spent this run: ${details['spent_this_run_usd']:.8f}"
    )
    if details["question_vectors_embedded_now"] == 0:
        print("nothing was sent to OpenAI")
    print(f"mean search latency: {_fmt(report['summary']['mean_latency_seconds'])}s")
    for name, group in report["by_dataset"].items():
        print(
            f"  {name}: n={group['n_questions']} ({group['n_answerable']} answerable)  "
            f"recall={_fmt(group['recall_at_k'])}  mrr={_fmt(group['mrr'])}"
        )
    cost = report.get("diagnostics", {}).get("rerank")
    if cost:
        latency = cost["added_latency_seconds"]
        print(
            f"added latency per question (reranking step only): median {_fmt(latency['median'])}s, "
            f"slowest {_fmt(latency['slowest'])}s, mean {_fmt(latency['mean'])}s; "
            f"model load {cost['model_load_seconds']}s"
        )
        peak = cost["peak_memory_mb"]
        print(
            "peak memory of this process: "
            + ("unknown (psutil is not installed)" if peak is None else f"{peak:,.0f} MB")
            + f" (limit {cost['peak_memory_limit_mb']:,} MB; source: {cost['peak_memory_source']})"
        )
    keyword = report.get("diagnostics", {}).get("keyword_only")
    if keyword:
        print(
            f"keyword-only (diagnostic, not a row): recall@{keyword['k']} "
            f"{_fmt(keyword['summary']['recall_at_k'])}   MRR {_fmt(keyword['summary']['mrr'])}"
        )
        for name, group in keyword["by_dataset"].items():
            print(f"  {name}: recall={_fmt(group['recall_at_k'])}  mrr={_fmt(group['mrr'])}")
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


def check_workspaces(
    sessions: sessionmaker[Session],
    datasets: list[str],
    embedding_model: str = EMBEDDING_MODEL,
) -> str | None:
    """A message if the database is unreachable or a workspace has no documents, else None.

    Only the rows made by ``embedding_model`` count: another model's rows are not documents a
    search with this model can find.
    """
    try:
        with sessions() as session:
            session.execute(text("SELECT 1"))
            for dataset in datasets:
                scope_to_workspace(session, WORKSPACES[dataset])
                stored = session.scalar(
                    select(func.count())
                    .select_from(Chunk)
                    .where(
                        Chunk.workspace_id == WORKSPACES[dataset],
                        Chunk.embedding_model == embedding_model,
                    )
                )
                if not stored:
                    if embedding_model == EMBEDDING_MODEL:
                        return (
                            f"No documents are stored in workspace '{WORKSPACES[dataset]}'. "
                            "Run python -m src.ingestion.ingest first."
                        )
                    return (
                        f"No documents are stored in workspace '{WORKSPACES[dataset]}' for "
                        f"embedding model '{embedding_model}'. Run "
                        f"{REEMBED_COMMAND.get(embedding_model, 'python -m eval.reembed')} first."
                    )
    except Exception as exc:
        return (
            f"cannot reach the database: {type(exc).__name__} (is it running? docker compose up -d)"
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--dataset", choices=[*DATASET_FILES, "all"], default="all")
    parser.add_argument("--pipeline", choices=PIPELINES, default="stub")
    parser.add_argument("-k", type=int, default=5, help="retrieval cutoff (default 5)")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="use only N questions per dataset, spread evenly through each one",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--yes", action="store_true", help="confirm that a paid pipeline may spend money"
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=DEFAULT_MAX_COST_USD,
        help=f"stop before spending more than this on answers (default {DEFAULT_MAX_COST_USD})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="estimate the cost of a paid pipeline without generating or judging anything",
    )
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
        default=DEFAULT_MAX_JUDGE_CALLS,
        help="stop if more than this many paid judge calls are needed "
        f"(default {DEFAULT_MAX_JUDGE_CALLS})",
    )
    parser.add_argument("--judge-model", default=None, help="override JUDGE_MODEL from .env")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="score the naive pipeline's search alone, from stored question vectors: no answer "
        "model, no judge (free once the question vectors are stored)",
    )
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVALS,
        default="vector",
        help="how the naive pipeline finds its chunks: vector search alone (row 1, the default) "
        "or hybrid search (vector plus keyword, merged by reciprocal rank fusion)",
    )
    parser.add_argument(
        "--embedding-model",
        choices=list(EMBEDDING_MODELS),
        default=EMBEDDING_MODEL,
        help="whose vectors a retrieval-only run searches with (default: the small model of "
        "row 1). The large model's vectors must have been stored first (python -m eval.reembed)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(NEW_STEPS),
        default=None,
        help="graph: switch new steps on (only citation, row 10, is built)",
    )
    parser.add_argument(
        "--stage",
        choices=list(ROW10_STAGES),
        default=None,
        help="row 10 (k 5): the pilot (golden questions, cap $0.35) or the full run (cap "
        "$1.50); the row 12 control (-k 10): pilot cap $0.65, full run cap $2.00",
    )
    parser.add_argument(
        "--compare-to",
        type=Path,
        default=ROW1_RUN_FILE,
        help="graph check: the score file to reproduce (default: row 1's)",
    )
    parser.add_argument(
        "--row10-file",
        type=Path,
        default=ROW10_SCORE_FILE,
        help="row 12 control: row 10's full run, the baseline of its keep rule",
    )
    parser.add_argument(
        "--rejudged",
        type=Path,
        default=ROW1_REJUDGED_FILE,
        help="graph check: row 1's verdicts with v2 and f2",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.max_judge_calls < 0:
        parser.error("--max-judge-calls cannot be negative")
    if args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")
    if args.judge and args.judge_dry_run:
        parser.error("use either --judge or --judge-dry-run, not both")
    if args.embedding_model != EMBEDDING_MODEL and not (
        args.retrieval_only and args.pipeline == "naive"
    ):
        parser.error(
            "--embedding-model other than the default is for --pipeline naive --retrieval-only "
            "runs: a paid run with another model exists only if the change is kept"
        )
    if args.retrieval == "rerank" and not args.retrieval_only:
        parser.error(
            "--retrieval rerank is for --retrieval-only runs: a paid, reranked run exists only "
            "if the change is kept"
        )
    if args.retrieval != "vector" and args.pipeline != "naive":
        parser.error("--retrieval is for the naive pipeline: add --pipeline naive")
    if args.retrieval_only and args.pipeline != "naive":
        parser.error(
            "--retrieval-only scores the search of the naive pipeline: add --pipeline naive"
        )
    if args.retrieval_only and (args.judge or args.judge_dry_run or args.dry_run):
        parser.error("--retrieval-only uses no answer model and no judge; drop the other flags")
    if args.pipeline == "graph" and args.steps:
        if args.steps != ["citation"]:
            parser.error("only the citation step is built (row 10): use --steps citation")
        if args.stage is None:
            parser.error("row 10 runs in stages: add --stage pilot or --stage full")
        if args.judge or args.judge_dry_run or args.limit is not None or args.dataset != "all":
            parser.error("row 10 judges with v2/f2 itself and picks its questions by --stage")
        return run_cited(
            args.stage,
            k=args.k,
            out_dir=args.out_dir,
            yes=args.yes,
            dry_run=args.dry_run,
            compare_to=args.compare_to,
            rejudged_file=args.rejudged,
            row10_file=args.row10_file,
        )
    if args.stage is not None:
        parser.error("--stage is for row 10: add --pipeline graph --steps citation")
    if args.pipeline == "graph":
        if args.judge or args.judge_dry_run:
            parser.error(
                "the graph check reads verdicts from the judge cache only; drop judge flags"
            )
        if args.limit is not None or args.dataset != "all":
            parser.error(
                "the graph check compares all 197 questions with row 1; drop --limit/--dataset"
            )
        return run_graph_check(
            load_datasets(list(DATASET_FILES)),
            k=args.k,
            out_dir=args.out_dir,
            compare_to=args.compare_to,
            rejudged_file=args.rejudged,
            dry_run=args.dry_run,
        )
    paid = args.pipeline == "naive" and not args.retrieval_only
    if args.dry_run and not paid:
        parser.error("--dry-run is for the paid naive pipeline; use --judge-dry-run for the judge")
    if args.dry_run and (args.judge or args.judge_dry_run):
        parser.error("--dry-run already estimates the judging; do not combine it with judge flags")

    datasets = list(DATASET_FILES) if args.dataset == "all" else [args.dataset]
    questions = select_questions(load_datasets(datasets), args.limit)

    if args.retrieval_only:
        started = datetime.now(UTC)
        outcome = run_retrieval_only(
            questions,
            k=args.k,
            yes=args.yes,
            max_cost_usd=args.max_cost_usd,
            retrieval=args.retrieval,
            embedding_model=args.embedding_model,
        )
        if isinstance(outcome, int):
            return outcome
        results, info, diagnostics = outcome
        # Vector files keep the name they had; others never match a vector file's name.
        retrieval_part = "" if args.retrieval == "vector" else f"-{args.retrieval}"
        # The default model keeps the name it always had; another model's files carry its name.
        model_slug = re.sub(r"[^a-z0-9]+", "-", args.embedding_model.lower())
        model_part = "" if args.embedding_model == EMBEDDING_MODEL else f"-{model_slug}"
        pipeline_name = args.pipeline + retrieval_part + model_part + RETRIEVAL_ONLY_SUFFIX
        report = build_report(
            results,
            pipeline_name=pipeline_name,
            datasets=datasets,
            k=args.k,
            judge_info=None,
            started=started,
            pipeline_info=info,
            limit=args.limit,
            retrieval_only=True,
            diagnostics=diagnostics,
        )
        write_report(report, args.out_dir, started, datasets, pipeline_name)
        return 0

    if paid and not args.dry_run and not args.yes:
        print(
            "This would spend money on answers. Run with --dry-run first to see the estimate, "
            "then add --yes to go ahead."
        )
        return 2

    # Nothing paid or judged is touched unless asked for. A plain run never reads .env.
    settings = get_settings() if (paid or args.judge or args.judge_dry_run) else None
    sessions: sessionmaker[Session] | None = None
    if paid:
        assert settings is not None
        if settings.openai_api_key is None:
            print("OPENAI_API_KEY is not set in .env")
            return 2
        sessions = make_session_factory(make_engine())
        problem = check_workspaces(sessions, list(dict.fromkeys(q.dataset for q in questions)))
        if problem:
            print(problem)
            return 2

    judge: Judge | None = None
    judge_info: dict[str, Any] | None = None
    judge_model = ""
    if settings is not None and (args.judge or args.judge_dry_run or args.dry_run):
        judge_model = args.judge_model or settings.judge_model
    if args.judge or args.judge_dry_run:
        assert settings is not None
        effort = settings.judge_reasoning_effort
        cache = JudgeCache(args.out_dir / "judge_cache.jsonl")
        if args.judge_dry_run:
            judge = DryRunJudge(judge_model, cache, effort)
        else:
            try:
                inner = make_openai_judge(judge_model, effort, settings.openai_api_key)
            except JudgeError as exc:
                print(f"judge error: {exc}")
                return 2
            judge = CachedJudge(inner, cache, args.max_judge_calls, effort)

    started = datetime.now(UTC)
    info: dict[str, Any] = {}
    dry_llm: DryRunLLM | None = None
    pipeline_name = args.pipeline
    try:
        if paid:
            assert settings is not None and sessions is not None
            info = new_pipeline_info(settings, args.k, args.retrieval)
            if args.retrieval == "hybrid":
                pipeline_name = "naive-hybrid"  # its score file never overwrites a vector one
            if args.dry_run:
                dry_llm = DryRunLLM(settings.answer_model, TiktokenEncoder())
            results = run_naive(
                questions,
                k=args.k,
                settings=settings,
                sessions=sessions,
                cache=AnswerCache(args.out_dir / "answer_cache.jsonl"),
                max_cost_usd=args.max_cost_usd,
                dry_llm=dry_llm,
                judge=judge,
                info=info,
                retrieval=args.retrieval,
            )
        else:
            pipeline = build_pipeline(args.pipeline, questions)
            pipeline_name = pipeline.name
            results = evaluate(pipeline, questions, args.k, judge)
    except BudgetExceeded:
        print(
            f"stopped: the next answer would pass the --max-cost-usd cap of "
            f"${args.max_cost_usd:.2f} (spent this run: ${info['spent_this_run_usd']:.4f})"
        )
        print("no score file was written; finished answers are saved, so a rerun continues")
        return 2
    except JudgeError as exc:
        print(f"judge error: {exc}")
        print("no score file was written")
        return 2

    if dry_llm is not None:
        return print_pipeline_dry_run(info, dry_llm, questions, judge_model)
    if isinstance(judge, DryRunJudge):
        return print_dry_run(judge, args.max_judge_calls)

    if isinstance(judge, CachedJudge):
        judge_info = {
            "model": judge.model,
            "reasoning_effort": effort,
            "prompt_version": PROMPT_VERSION,
            "new_calls": judge.calls,
            "cache_hits": judge.cache_hits,
            **judge.spend(),
        }
    report = build_report(
        results,
        pipeline_name=pipeline_name,
        datasets=datasets,
        k=args.k,
        judge_info=judge_info,
        started=started,
        pipeline_info=info or None,
        limit=args.limit,
    )
    write_report(report, args.out_dir, started, datasets, pipeline_name)
    return 0


def write_report(
    report: dict[str, Any],
    out_dir: Path,
    started: datetime,
    datasets: list[str],
    pipeline_name: str,
) -> None:
    """Save the score file and print its summary (counts and scores only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{stamp}_{'+'.join(datasets)}_{pipeline_name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(report, out_path)


if __name__ == "__main__":
    sys.exit(main())
