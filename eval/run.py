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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from eval.answer_cache import AnswerCache, BudgetExceeded, CachedPipeline, corpus_fingerprint
from eval.datasets import DATASET_FILES, EvalQuestion, load_datasets
from eval.judge import (
    PROMPT_VERSION,
    CachedJudge,
    DryRunJudge,
    JudgeCache,
    JudgeError,
    estimate_cost,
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
from src.common.config import Settings, get_settings
from src.common.db import make_engine, make_session_factory
from src.common.interfaces import Pipeline, Reranker
from src.common.models import TEXT_SEARCH_CONFIG, Chunk
from src.common.types import Answer
from src.generation.answer import ABSTAIN_REPLY, ANSWER_PROMPT_VERSION, SYSTEM_PROMPT
from src.generation.llm import LLM, LLMResult, OpenAILLM, llm_cost_usd
from src.generation.naive import NaivePipeline
from src.ingestion.cache import CachePlan, EmbeddingCache, embed_with_cache
from src.ingestion.chunking import EMBEDDING_MODEL, Encoder, TiktokenEncoder
from src.ingestion.embedder import EMBEDDING_MODELS, OpenAIEmbedder
from src.ingestion.embedder import cost_usd as embedding_cost_usd
from src.ingestion.embedder import embedding_model as embedding_spec
from src.retrieval import rerank as reranking
from src.retrieval.hybrid import (
    KEYWORD_LIST_SIZE,
    RRF_CONSTANT,
    VECTOR_LIST_SIZE,
    hybrid_search,
    keyword_search,
)
from src.retrieval.vector import SearchHit, as_retrieved, search

RESULTS_DIR = Path(__file__).parent / "results"
PIPELINES = ["stub", "oracle", "wrong-numbers", "wrong-swap", "naive"]
# How the naive pipeline finds its chunks. "vector" is row 1 and the default.
RETRIEVALS = ["vector", "hybrid", "rerank"]
# The settings of hybrid search, fixed in eval/ablation.md (row 5). They are written into every
# hybrid score file and into the answer-cache key of a hybrid run, never into a vector run's.
HYBRID_SETTINGS = {
    "vector_list_size": VECTOR_LIST_SIZE,
    "keyword_list_size": KEYWORD_LIST_SIZE,
    "rrf_constant": RRF_CONSTANT,
    "text_search_config": TEXT_SEARCH_CONFIG,
}
# The settings of the reranker, fixed in eval/ablation.md (row 6). Written into every rerank score
# file. A rerank run is retrieval only: a paid, reranked run exists only if the change is kept.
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
        except BudgetExceeded:
            raise  # stop the whole run: the answers finished so far are already saved
        except Exception as exc:  # record the type only, never the message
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
    inner = NaivePipeline(
        session_factory=sessions,
        workspace_id=workspace,
        embedder=OpenAIEmbedder(settings.openai_api_key),  # type: ignore[arg-type]  # checked by caller
        llm=llm,
        k=k,
        retrieval=retrieval,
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
