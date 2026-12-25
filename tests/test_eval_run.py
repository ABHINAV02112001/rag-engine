import fnmatch
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from sqlalchemy import delete
from sqlalchemy import text as sql
from sqlalchemy.orm import sessionmaker

import eval.run as run_module
from eval.answer_cache import (
    AnswerCache,
    BudgetExceeded,
    CachedAnswer,
    CachedPipeline,
    answer_cache_key,
    corpus_fingerprint,
)
from eval.datasets import EvalQuestion, load_datasets
from eval.experiments.rerank import RerankerUnavailable
from eval.judge import (
    JudgeError,
    JudgeUsage,
    LLMJudge,
    cache_key,
    cache_key_v2,
    faithfulness_cache_key,
    faithfulness_cache_key_f2,
)
from eval.judge_base import JudgeVerdict
from eval.metrics import summarize
from eval.run import evaluate, main, select_questions
from eval.stub import OraclePipeline, StubPipeline
from src.agent.graph import NEW_STEPS, GraphPipeline, GraphSettings
from src.common.config import Settings
from src.common.models import Chunk
from src.common.types import Answer, RetrievedChunk
from src.generation.llm import LLMError, LLMResult
from src.ingestion.cache import text_sha256
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import LARGE_EMBEDDING_MODEL, META_EMBEDDING_MODEL, EmbeddingResult
from tests.conftest import needs_package
from tests.test_eval_judge import FakeInvoke
from tests.test_ingestion_chunking import WordEncoder
from tests.test_retrieval_vector import blend, unit
from tests.test_retrieval_vector import store as store_chunks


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


# --- --limit: a small, evenly spread sample --------------------------------------------------


def test_limit_spreads_questions_evenly_through_each_dataset(questions) -> None:
    chosen = select_questions(questions, 10)
    golden = [q for q in chosen if q.dataset == "golden"]
    finance = [q for q in chosen if q.dataset == "financebench"]
    assert (len(golden), len(finance)) == (10, 10)
    # "The first 10" would be one paper. An even spread reaches every document.
    assert {q.document for q in golden} == {
        "fed-mpr-2026-07",
        "lost-in-the-middle",
        "nist-ai-rmf-1-0",
    }
    assert any(q.is_unanswerable for q in golden)
    assert select_questions(questions, 10) == chosen  # the same sample every time


def test_limit_keeps_the_order_and_handles_the_edges(questions) -> None:
    assert select_questions(questions, None) is questions
    assert select_questions(questions, 1000) == questions  # more than exist: everything
    assert [q.id for q in select_questions(questions, 1)] == ["paper-01", "fb-03029"]
    positions = [questions.index(q) for q in select_questions(questions, 5)]
    assert positions == sorted(positions)


@pytest.mark.parametrize("flag", [["--limit", "0"], ["--limit", "-1"], ["--max-cost-usd", "0"]])
def test_bad_limits_and_caps_are_rejected(tmp_path: Path, flag: list[str]) -> None:
    with pytest.raises(SystemExit):
        main([*flag, "--out-dir", str(tmp_path)])


def test_limit_works_with_the_free_pipelines_too(tmp_path: Path) -> None:
    assert main(["--pipeline", "oracle", "--limit", "3", "--out-dir", str(tmp_path)]) == 0
    report = json.loads(next(tmp_path.glob("*_oracle.json")).read_text(encoding="utf-8"))
    assert report["summary"]["n_questions"] == 6 and report["run"]["limit_per_dataset"] == 3


# --- the naive pipeline, through the command --------------------------------------------------

PASSAGE_A = "PASSAGE-A secret filing text"
PASSAGE_B = "PASSAGE-B secret filing text"


class FakeEmbedder:
    built = 0
    sent = 0  # texts sent for embedding, over all instances
    models: list[str] = []  # the model each instance was built for

    def __init__(self, key, model: str = EMBEDDING_MODEL) -> None:
        FakeEmbedder.built += 1
        FakeEmbedder.models.append(model)
        self.model = model
        self.reported_models: list[str] = []  # as the real embedder: what the API's replies said

    def embed_batch(self, texts) -> EmbeddingResult:
        FakeEmbedder.sent += len(texts)
        if self.model == LARGE_EMBEDDING_MODEL and not self.reported_models:
            self.reported_models.append("text-embedding-3-large")
        return EmbeddingResult(vectors=[unit(0) for _ in texts], billed_tokens=12)


class FakeAnswerLLM:
    instances = 0
    calls = 0

    def __init__(self, key, model, effort) -> None:
        FakeAnswerLLM.instances += 1
        self.model = model

    def generate(self, system: str, user: str) -> LLMResult:
        FakeAnswerLLM.calls += 1
        # A different answer each time, so the judge sees four distinct answers to check.
        return LLMResult(
            text=f"The answer is {FakeAnswerLLM.calls}.", input_tokens=4000, output_tokens=20
        )


@pytest.fixture
def naive(monkeypatch: pytest.MonkeyPatch, engine, session):
    """The command wired to the throwaway database and fake models: nothing real is touched."""
    FakeEmbedder.built = FakeEmbedder.sent = FakeAnswerLLM.instances = FakeAnswerLLM.calls = 0
    FakeEmbedder.models = []
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(run_module, "make_engine", lambda: engine)
    monkeypatch.setattr(run_module, "get_settings", lambda: settings)
    monkeypatch.setattr(run_module, "OpenAIEmbedder", FakeEmbedder)
    monkeypatch.setattr(run_module, "OpenAILLM", FakeAnswerLLM)
    monkeypatch.setattr(run_module, "TiktokenEncoder", WordEncoder)
    for workspace in ("eval-golden", "eval-financebench"):
        store_chunks(
            session,
            workspace=workspace,
            document="docX",
            model=EMBEDDING_MODEL,
            chunks=[(unit(0), [1], PASSAGE_A), (blend(0, 1, 0.8), [2], PASSAGE_B)],
        )
    return SimpleNamespace(monkeypatch=monkeypatch, session=session)


def naive_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["--pipeline", "naive", "--limit", "2", "--out-dir", str(tmp_path), *extra]


def newest_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob("*_naive.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def test_a_paid_run_is_refused_without_yes_and_builds_nothing(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path)) == 2
    assert "--yes" in capsys.readouterr().out
    assert FakeEmbedder.built == 0 and FakeAnswerLLM.instances == 0
    assert list(tmp_path.iterdir()) == []


def test_a_naive_run_scores_the_pipeline_and_reports_what_it_spent(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path, "--yes")) == 0
    out = capsys.readouterr().out
    report = newest_report(tmp_path)

    assert report["run"]["pipeline"] == "naive" and report["run"]["limit_per_dataset"] == 2
    details = report["run"]["pipeline_details"]
    assert (details["cache_hits"], details["cache_misses"]) == (0, 4)
    assert details["spent_this_run_usd"] == pytest.approx(4 * 0.0041, rel=0.01)
    assert details["answer_model"] == "gpt-6.1-terra" and details["k"] == 5
    assert len(report["results"]) == 4 and FakeAnswerLLM.calls == 4
    assert all(r["cost_usd"] > 0 and r["latency_seconds"] is not None for r in report["results"])
    assert "0 reused from the cache, 4 generated now" in out and "pipeline cost:" in out
    assert (tmp_path / "answer_cache.jsonl").exists()


def test_each_dataset_searches_its_own_workspace(naive, tmp_path) -> None:
    # Only the golden workspace holds a chunk of "docGolden"; only financebench holds "docFin".
    naive.session.execute(delete(Chunk))
    naive.session.commit()
    store_chunks(
        naive.session,
        workspace="eval-golden",
        document="docGolden",
        model=EMBEDDING_MODEL,
        chunks=[(unit(0), [1], "golden passage")],
    )
    store_chunks(
        naive.session,
        workspace="eval-financebench",
        document="docFin",
        model=EMBEDDING_MODEL,
        chunks=[(unit(0), [1], "finance passage")],
    )
    assert main(naive_args(tmp_path, "--yes")) == 0
    for result in newest_report(tmp_path)["results"]:
        expected = "docGolden" if result["dataset"] == "golden" else "docFin"
        assert {c["document"] for c in result["retrieved"]} == {expected}


def test_a_second_run_costs_nothing_and_reports_the_same_costs(naive, tmp_path, capsys) -> None:
    args = naive_args(tmp_path, "--yes")
    assert main(args) == 0
    first = newest_report(tmp_path)
    capsys.readouterr()

    assert main(args) == 0
    out = capsys.readouterr().out
    second = newest_report(tmp_path)
    assert FakeAnswerLLM.calls == 4  # no new model calls
    details = second["run"]["pipeline_details"]
    assert (details["cache_hits"], details["cache_misses"], details["spent_this_run_usd"]) == (
        4,
        0,
        0.0,
    )
    assert second["summary"]["total_cost_usd"] == pytest.approx(first["summary"]["total_cost_usd"])
    assert "4 reused from the cache, 0 generated now" in out


def test_the_judge_checks_faithfulness_against_the_stored_passages(naive, tmp_path) -> None:
    invoke = FakeInvoke()
    naive.monkeypatch.setattr(
        run_module, "make_openai_judge", lambda model, effort, key: LLMJudge(model, invoke)
    )
    assert main(naive_args(tmp_path, "--yes", "--judge")) == 0
    report = newest_report(tmp_path)
    assert report["summary"]["n_faithfulness_checks"] == 4
    assert report["summary"]["faithfulness_rate"] == 1.0  # the fake judge says "supported"
    asked = [user for _, user in invoke.prompts if "<passage" in user]
    assert len(asked) == 4 and all(PASSAGE_A in user for user in asked)


def test_the_score_file_and_console_show_what_the_judge_spent(naive, tmp_path, capsys) -> None:
    usage = JudgeUsage()
    fake = FakeInvoke()

    def billed_invoke(system: str, user: str) -> JudgeVerdict:
        usage.input_tokens += 1000
        usage.output_tokens += 10
        return fake(system, user)

    naive.monkeypatch.setattr(
        run_module,
        "make_openai_judge",
        lambda model, effort, key: LLMJudge(model, billed_invoke, usage),
    )
    assert main(naive_args(tmp_path, "--yes", "--judge")) == 0
    out = capsys.readouterr().out
    report = newest_report(tmp_path)
    judge = report["run"]["judge"]
    assert judge["new_calls"] == 8  # 4 correctness checks and 4 faithfulness checks
    assert (judge["input_tokens"], judge["output_tokens"]) == (8000, 80)
    assert judge["cost_usd"] == pytest.approx((8000 * 0.10 + 80 * 0.50) / 1e6)
    answers = report["run"]["pipeline_details"]["spent_this_run_usd"]
    assert report["run"]["spent_this_run_usd"] == pytest.approx(
        answers + judge["cost_usd"], abs=1e-6
    )
    assert "judge spent this run: $0.0008 (8,000 input and 80 output tokens billed)" in out
    assert "total spent this run, answers and judge: $" in out


def test_a_run_without_billing_information_says_the_total_is_unknown(naive, tmp_path) -> None:
    naive.monkeypatch.setattr(
        run_module, "make_openai_judge", lambda model, effort, key: LLMJudge(model, FakeInvoke())
    )
    assert main(naive_args(tmp_path, "--yes", "--judge")) == 0
    report = newest_report(tmp_path)
    assert report["run"]["judge"]["cost_usd"] is None
    assert report["run"]["spent_this_run_usd"] is None


def test_saved_files_and_the_console_never_contain_passage_or_question_text(
    naive, tmp_path, capsys
) -> None:
    naive.monkeypatch.setattr(
        run_module, "make_openai_judge", lambda model, effort, key: LLMJudge(model, FakeInvoke())
    )
    assert main(naive_args(tmp_path, "--yes", "--judge")) == 0
    printed = capsys.readouterr().out
    saved = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json*"))
    asked = select_questions(load_datasets(["golden", "financebench"]), 2)
    for text in (PASSAGE_A, PASSAGE_B):
        assert text not in printed and text not in saved
    for q in asked:
        assert q.question not in printed and q.question not in saved


def test_the_cap_stops_a_run_and_a_rerun_finishes_it(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path, "--yes", "--max-cost-usd", "0.005")) == 2
    out = capsys.readouterr().out
    assert "stopped" in out and "no score file was written" in out
    assert list(tmp_path.glob("*_naive.json")) == []
    assert FakeAnswerLLM.calls == 2  # the golden questions finished; financebench was refused

    assert main(naive_args(tmp_path, "--yes", "--max-cost-usd", "1")) == 0
    assert FakeAnswerLLM.calls == 4  # only the two missing answers were paid for
    details = newest_report(tmp_path)["run"]["pipeline_details"]
    assert (details["cache_hits"], details["cache_misses"]) == (2, 2)


def test_an_empty_workspace_is_reported_before_anything_is_spent(naive, tmp_path, capsys) -> None:
    naive.session.execute(delete(Chunk).where(Chunk.workspace_id == "eval-financebench"))
    naive.session.commit()
    assert main(naive_args(tmp_path, "--yes")) == 2
    assert "No documents are stored in workspace 'eval-financebench'" in capsys.readouterr().out
    assert FakeAnswerLLM.calls == 0


def test_a_missing_openai_key_is_reported(naive, tmp_path, capsys) -> None:
    no_key = Settings(_env_file=None, openai_api_key=None)
    naive.monkeypatch.setattr(run_module, "get_settings", lambda: no_key)
    assert main(naive_args(tmp_path, "--yes")) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out


# --- the dry run ------------------------------------------------------------------------------


def test_a_dry_run_estimates_the_cost_and_generates_nothing(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "dry run for the naive pipeline" in out and "answers to generate: 4" in out
    assert "estimated total: $" in out and "no score file was written" in out
    assert FakeAnswerLLM.instances == 0 and FakeAnswerLLM.calls == 0
    assert list(tmp_path.iterdir()) == []  # no score file, and no pretend answers saved


def test_a_dry_run_finds_answers_that_are_already_saved(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path, "--yes")) == 0
    capsys.readouterr()
    assert main(naive_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "answers already cached (free): 4" in out and "answers to generate: 0" in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--pipeline", "stub"],
        ["--pipeline", "naive", "--judge"],
        ["--pipeline", "naive", "--judge-dry-run"],
    ],
)
def test_the_dry_run_flag_is_only_for_the_paid_pipeline_on_its_own(tmp_path, extra) -> None:
    with pytest.raises(SystemExit):
        main([*extra, "--dry-run", "--out-dir", str(tmp_path)])


def test_command_can_run_on_one_dataset(tmp_path: Path) -> None:
    assert main(["--dataset", "golden", "--out-dir", str(tmp_path)]) == 0
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["summary"]["n_questions"] == 47
    assert report["run"]["pipeline"] == "stub"


def test_command_rejects_a_bad_cutoff(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["-k", "0", "--out-dir", str(tmp_path)])


# --- retrieval only: no answer model, no judge, stored question vectors -----------------------


@pytest.fixture
def retrieval(naive, engine):
    """The naive fixture with no question vectors stored yet."""
    with engine.begin() as connection:
        connection.execute(sql("TRUNCATE embedding_cache"))
    naive.engine = engine
    return naive


def retrieval_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["--pipeline", "naive", "--retrieval-only", "--limit", "2"] + [
        "--out-dir",
        str(tmp_path),
        *extra,
    ]


def retrieval_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob("*_naive-retrieval-only.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def stored_vectors(engine) -> int:
    with engine.connect() as connection:
        return connection.scalar(sql("SELECT count(*) FROM embedding_cache"))


def without_latency(report: dict) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "latency_seconds"} for r in report["results"]]


def test_retrieval_only_stops_and_shows_the_cost_when_question_vectors_are_missing(
    retrieval, tmp_path, capsys
) -> None:
    assert main(retrieval_args(tmp_path)) == 2
    out = capsys.readouterr().out
    assert "4 of 4 question vectors are not stored" in out
    assert "about $" in out and "nothing was sent" in out
    assert FakeEmbedder.built == 0 and FakeEmbedder.sent == 0
    assert stored_vectors(retrieval.engine) == 0
    assert list(tmp_path.iterdir()) == []
    for q in select_questions(load_datasets(["golden", "financebench"]), 2):
        assert q.question not in out


def test_retrieval_only_embeds_missing_questions_once_then_sends_nothing(
    retrieval, tmp_path, capsys
) -> None:
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    first = retrieval_report(tmp_path)
    assert FakeEmbedder.sent == 4 and stored_vectors(retrieval.engine) == 4
    assert FakeAnswerLLM.instances == 0  # no answer model
    assert first["run"]["retrieval_only"] is True
    assert first["run"]["judge"]["enabled"] is False
    assert first["run"]["pipeline"] == "naive-retrieval-only"
    details = first["run"]["pipeline_details"]
    assert details["question_vectors_stored_before"] == 0
    assert details["question_vectors_embedded_now"] == 4
    assert details["spent_this_run_usd"] > 0
    capsys.readouterr()

    built = FakeEmbedder.built
    assert main(retrieval_args(tmp_path)) == 0  # no --yes needed: nothing to buy
    out = capsys.readouterr().out
    second = retrieval_report(tmp_path)
    assert FakeEmbedder.sent == 4 and FakeEmbedder.built == built  # nothing new was embedded
    details = second["run"]["pipeline_details"]
    assert details["question_vectors_stored_before"] == 4
    assert details["question_vectors_embedded_now"] == 0
    assert details["spent_this_run_usd"] == 0.0
    assert without_latency(second) == without_latency(first)
    assert "nothing was sent to OpenAI" in out


def test_retrieval_only_has_no_answer_scores(retrieval, tmp_path) -> None:
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    report = retrieval_report(tmp_path)
    for group in [report["summary"], *report["by_dataset"].values()]:
        assert group["abstain_rate_on_unanswerable"] is None
        assert group["false_abstain_rate_on_answerable"] is None
        assert group["correct_rate_on_answerable"] is None
    assert all(r["answer_text"] == "" and not r["judged"] for r in report["results"])


def test_retrieval_only_respects_the_cost_cap_before_embedding(retrieval, tmp_path, capsys) -> None:
    assert main(retrieval_args(tmp_path, "--yes", "--max-cost-usd", "0.0000000001")) == 2
    assert "--max-cost-usd" in capsys.readouterr().out
    assert FakeEmbedder.sent == 0 and list(tmp_path.iterdir()) == []


class HashEmbedder:
    """A different, repeatable vector for every text, so questions rank chunks differently."""

    model = EMBEDDING_MODEL

    def __init__(self, key, model: str = EMBEDDING_MODEL) -> None:
        pass

    @staticmethod
    def vector(text_: str) -> list[float]:
        digest = hashlib.sha256(text_.encode("utf-8")).digest()
        return blend(digest[0] % 8, 8 + digest[1] % 8, 0.3 + 0.6 * digest[2] / 255)

    def embed_batch(self, texts) -> EmbeddingResult:
        return EmbeddingResult(vectors=[self.vector(t) for t in texts], billed_tokens=12)


def test_retrieval_only_reproduces_the_naive_pipelines_retrieval_from_the_same_vectors(
    retrieval, tmp_path
) -> None:
    """The vector arm of a retrieval-only run scores exactly what the paid pipeline scored."""
    retrieval.monkeypatch.setattr(run_module, "OpenAIEmbedder", HashEmbedder)
    retrieval.session.execute(delete(Chunk))
    retrieval.session.commit()
    asked = select_questions(load_datasets(["golden", "financebench"]), 2)
    for i, q in enumerate(asked):
        workspace = run_module.WORKSPACES[q.dataset]
        gold = q.pages or [1]
        store_chunks(
            retrieval.session,
            workspace=workspace,
            document=q.document,
            model=EMBEDDING_MODEL,
            chunks=[
                (HashEmbedder.vector(q.question), gold, "the right page"),
                (unit(i), [gold[0] + 1], "a wrong page"),
                (blend(i, 9, 0.5), [gold[0] + 2], "another wrong page"),
            ],
        )
        store_chunks(
            retrieval.session,
            workspace=workspace,
            document=f"other-{i}",
            model=EMBEDDING_MODEL,
            chunks=[(unit(8 + i), gold, "the same page number in another document")],
        )

    assert main(naive_args(tmp_path, "--yes")) == 0
    paid = newest_report(tmp_path)
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    free = retrieval_report(tmp_path)

    def retrieval_of(report: dict) -> dict:
        return {
            r["id"]: (r["retrieved"], r["recall"], r["reciprocal_rank"]) for r in report["results"]
        }

    assert retrieval_of(free) == retrieval_of(paid)
    for group in ("recall_at_k", "mrr"):
        assert free["summary"][group] == paid["summary"][group]
        for name in paid["by_dataset"]:
            assert free["by_dataset"][name][group] == paid["by_dataset"][name][group]
    assert any(r["recall"] for r in free["results"])  # not a comparison of empty results
    assert all(len(r["retrieved"]) == 5 for r in free["results"])


ROW_1_SCORE_FILE = run_module.RESULTS_DIR / "20261129T045027Z_golden+financebench_naive.json"


def full_retrieval_only_runs() -> list[Path]:
    """Local retrieval-only score files over all 197 questions with k = 5 (git-ignored)."""
    found = []
    pattern = "*_golden+financebench_naive-retrieval-only.json"
    for path in sorted(run_module.RESULTS_DIR.glob(pattern)):
        run = json.loads(path.read_text(encoding="utf-8"))["run"]
        if run["limit_per_dataset"] is None and run["k"] == 5:
            found.append(path)
    return found


def test_the_full_retrieval_only_vector_run_reproduces_row_1() -> None:
    """Row 1 of eval/notes/baseline-and-parsing.md, re-scored from the stored question vectors.

    The tolerance was fixed before the run: recall@5 over the 189 answerable questions within
    0.010 of Row 1's, and golden recall@5 equal to 1.000. MRR is printed, not checked: the stored
    vectors differ from the paid run's by rounding, which can swap the order of close chunks.

    Needs two local, git-ignored files: Row 1's score file and a full retrieval-only run
    (``uv run python -m eval.run --pipeline naive --retrieval-only``). Skipped without them.
    """
    runs = full_retrieval_only_runs()
    if not ROW_1_SCORE_FILE.exists() or not runs:
        pytest.skip("needs saved score files from eval/results/, not in the repository")
    row_1 = json.loads(ROW_1_SCORE_FILE.read_text(encoding="utf-8"))
    rerun = json.loads(runs[-1].read_text(encoding="utf-8"))
    for report in (row_1, rerun):
        assert report["summary"]["n_questions"] == 197
        assert report["summary"]["n_answerable"] == 189
    assert round(row_1["summary"]["recall_at_k"], 3) == 0.503  # the number recorded in row 1
    print(
        f"MRR (reported, not checked): row 1 {row_1['summary']['mrr']}, "
        f"retrieval-only {rerun['summary']['mrr']}"
    )
    assert abs(rerun["summary"]["recall_at_k"] - row_1["summary"]["recall_at_k"]) <= 0.010
    assert rerun["by_dataset"]["golden"]["recall_at_k"] == 1.0


@pytest.mark.parametrize(
    "extra",
    [
        ["--pipeline", "stub"],
        ["--pipeline", "naive", "--judge"],
        ["--pipeline", "naive", "--judge-dry-run"],
        ["--pipeline", "naive", "--dry-run"],
    ],
)
def test_retrieval_only_is_for_the_naive_pipeline_without_answers_or_judge(tmp_path, extra) -> None:
    with pytest.raises(SystemExit):
        main([*extra, "--retrieval-only", "--out-dir", str(tmp_path)])


# --- --retrieval hybrid: the vector default is unchanged -------------------------------------

KEYWORD_WORD = "zxqvword"


@pytest.fixture
def hybrid_corpus(retrieval):
    """One golden question whose answer is on page 2: far from the question in vector space, but
    the only chunk with the question's rare word. Six other pages sit close to the question."""
    question = EvalQuestion(
        id="g-1",
        dataset="golden",
        document="docZ",
        question=f"What does the {KEYWORD_WORD} section say?",
        expected_answer="something",
        pages=[2],
        type="single_fact",
    )
    retrieval.monkeypatch.setattr(run_module, "load_datasets", lambda names: [question])
    retrieval.session.execute(delete(Chunk))
    retrieval.session.commit()
    pages = (1, 3, 4, 5, 6, 7)
    near = [(blend(0, i, 0.95 - 0.02 * i), [p], f"filler page {p}") for i, p in enumerate(pages, 1)]
    store_chunks(
        retrieval.session,
        workspace="eval-golden",
        document="docZ",
        model=EMBEDDING_MODEL,
        chunks=[*near, (unit(9), [2], f"the {KEYWORD_WORD} section says something")],
    )
    return retrieval


def hybrid_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--pipeline",
        "naive",
        "--retrieval-only",
        "--retrieval",
        "hybrid",
        "--yes",
        "--out-dir",
        str(tmp_path),
        *extra,
    ]


def hybrid_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob("*_naive-hybrid-retrieval-only.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def test_retrieval_defaults_to_vector_and_rejects_other_values(tmp_path) -> None:
    with pytest.raises(SystemExit):
        main(["--retrieval", "keyword", "--out-dir", str(tmp_path)])
    assert run_module.build_parser().parse_args([]).retrieval == "vector"


def test_hybrid_search_finds_the_page_that_vector_search_alone_misses(
    hybrid_corpus, tmp_path
) -> None:
    assert main(retrieval_args(tmp_path, "--yes")) == 0  # vector first
    vector = retrieval_report(tmp_path)
    assert main(hybrid_args(tmp_path)) == 0
    hybrid = hybrid_report(tmp_path)

    assert vector["results"][0]["recall"] == 0.0  # page 2 is the 7th closest chunk
    assert hybrid["results"][0]["recall"] == 1.0
    assert hybrid["results"][0]["reciprocal_rank"] == 1.0
    assert hybrid["run"]["pipeline"] == "naive-hybrid-retrieval-only"
    details = hybrid["run"]["pipeline_details"]
    assert details["retrieval"] == "hybrid"
    assert details["vector_list_size"] == 30 and details["keyword_list_size"] == 30
    assert details["rrf_constant"] == 60 and details["text_search_config"] == "english"
    assert details["question_vectors_stored_before"] == 1  # the vector run stored it
    assert details["spent_this_run_usd"] == 0.0


def test_the_vector_report_names_its_retrieval_and_has_no_keyword_diagnostic(
    hybrid_corpus, tmp_path
) -> None:
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    report = retrieval_report(tmp_path)
    assert report["run"]["pipeline_details"]["retrieval"] == "vector"
    assert "diagnostics" not in report
    assert report["run"]["pipeline"] == "naive-retrieval-only"


def test_a_hybrid_run_reports_keyword_only_recall_as_a_diagnostic(
    hybrid_corpus, tmp_path, capsys
) -> None:
    assert main(hybrid_args(tmp_path)) == 0
    out = capsys.readouterr().out
    report = hybrid_report(tmp_path)
    keyword = report["diagnostics"]["keyword_only"]
    assert keyword["k"] == 5 and keyword["summary"]["n_answerable"] == 1
    assert keyword["summary"]["recall_at_k"] == 1.0 and keyword["summary"]["mrr"] == 1.0
    assert keyword["by_dataset"]["golden"]["recall_at_k"] == 1.0
    assert "keyword-only (diagnostic, not a row)" in out
    # A summary only: no second set of results, and no question or passage text anywhere.
    assert "results" not in keyword
    saved = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json"))
    assert KEYWORD_WORD not in out and KEYWORD_WORD not in saved


def test_keyword_only_scores_zero_when_no_chunk_shares_a_word(hybrid_corpus, tmp_path) -> None:
    hybrid_corpus.session.execute(delete(Chunk).where(Chunk.text.like(f"%{KEYWORD_WORD}%")))
    hybrid_corpus.session.commit()
    assert main(hybrid_args(tmp_path)) == 0
    keyword = hybrid_report(tmp_path)["diagnostics"]["keyword_only"]
    assert keyword["summary"]["recall_at_k"] == 0.0


def test_hybrid_embeds_each_question_once_and_reads_the_stored_vector_afterwards(
    hybrid_corpus, tmp_path
) -> None:
    assert main(hybrid_args(tmp_path)) == 0
    assert FakeEmbedder.sent == 1  # the one question, embedded once and stored
    assert main(hybrid_args(tmp_path)) == 0
    assert FakeEmbedder.sent == 1  # the second run reads the stored vector


def test_the_vector_answer_cache_key_is_exactly_what_it_was_before_hybrid_existed() -> None:
    settings = Settings(_env_file=None)
    parts = run_module.naive_key_parts(settings, "eval-golden", 5)
    assert parts == {
        "pipeline": "naive",
        "workspace": "eval-golden",
        "answer_model": settings.answer_model,
        "reasoning_effort": settings.answer_reasoning_effort,
        "embedding_model": EMBEDDING_MODEL,
        "k": 5,
        "prompt_version": "v1",
        "system_prompt_sha256": hashlib.sha256(
            run_module.SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest()[:16],
    }
    assert parts == run_module.naive_key_parts(settings, "eval-golden", 5, retrieval="vector")


def test_a_hybrid_run_has_its_own_answer_cache_key() -> None:
    settings = Settings(_env_file=None)
    vector = run_module.naive_key_parts(settings, "eval-golden", 5)
    hybrid = run_module.naive_key_parts(settings, "eval-golden", 5, retrieval="hybrid")
    assert hybrid == {**vector, "retrieval": "hybrid", **run_module.HYBRID_SETTINGS}
    assert hybrid["vector_list_size"] == 30 and hybrid["rrf_constant"] == 60
    key = answer_cache_key
    assert key(vector, "fp", "question?") != key(hybrid, "fp", "question?")


def test_a_paid_hybrid_run_does_not_reuse_or_disturb_the_vector_answers(
    naive, tmp_path, capsys
) -> None:
    args = naive_args(tmp_path, "--yes")
    assert main(args) == 0
    assert FakeAnswerLLM.calls == 4
    assert main([*args, "--retrieval", "hybrid"]) == 0
    assert FakeAnswerLLM.calls == 8  # a new key: four new answers
    hybrid_file = sorted(tmp_path.glob("*_naive-hybrid.json"))[-1]
    details = json.loads(hybrid_file.read_text(encoding="utf-8"))["run"]["pipeline_details"]
    assert details["retrieval"] == "hybrid" and details["cache_hits"] == 0
    capsys.readouterr()

    assert main(args) == 0  # the vector answers are still cached
    assert FakeAnswerLLM.calls == 8
    assert "4 reused from the cache, 0 generated now" in capsys.readouterr().out


def test_the_vector_dry_run_still_finds_its_answers_in_the_cache(naive, tmp_path, capsys) -> None:
    assert main(naive_args(tmp_path, "--yes")) == 0
    capsys.readouterr()
    assert main(naive_args(tmp_path, "--dry-run")) == 0  # no --retrieval: the default
    out = capsys.readouterr().out
    assert "answers already cached (free): 4" in out and "answers to generate: 0" in out


# --- --retrieval rerank: vector candidates, reordered by a (fake) reranker ----------------------


class ScriptedReranker:
    """Likes a passage that holds the rare word. Remembers every call. Loads nothing."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def score(self, question: str, passages) -> list[float]:
        self.calls.append(list(passages))
        return [1.0 if KEYWORD_WORD in p else 0.0 for p in passages]


@pytest.fixture
def reranking(hybrid_corpus):
    fake = ScriptedReranker()
    hybrid_corpus.monkeypatch.setattr(run_module, "load_reranker", lambda: fake)
    hybrid_corpus.fake = fake
    return hybrid_corpus


def rerank_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--pipeline",
        "naive",
        "--retrieval-only",
        "--retrieval",
        "rerank",
        "--yes",
        "--out-dir",
        str(tmp_path),
        *extra,
    ]


def rerank_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob("*_naive-rerank-retrieval-only.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def test_reranking_promotes_a_candidate_that_vector_search_ranked_seventh(
    reranking, tmp_path
) -> None:
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    assert retrieval_report(tmp_path)["results"][0]["recall"] == 0.0  # page 2 is 7th by vector
    assert main(rerank_args(tmp_path)) == 0
    report = rerank_report(tmp_path)
    assert report["results"][0]["recall"] == 1.0 and report["results"][0]["reciprocal_rank"] == 1.0
    assert [c["rank"] for c in report["results"][0]["retrieved"]] == [1, 2, 3, 4, 5]
    assert report["run"]["pipeline"] == "naive-rerank-retrieval-only"
    assert len(reranking.fake.calls) == 1 and len(reranking.fake.calls[0]) == 7  # all candidates


def test_a_rerank_run_records_its_settings_its_added_latency_and_its_peak_memory(
    reranking, tmp_path, capsys
) -> None:
    assert main(rerank_args(tmp_path)) == 0
    out = capsys.readouterr().out
    report = rerank_report(tmp_path)
    details = report["run"]["pipeline_details"]
    assert details["retrieval"] == "rerank" and details["candidates"] == 30
    assert details["model"] == "BAAI/bge-reranker-base" and details["max_length"] == 512
    assert details["model_revision"] == "2cfc18c9415c912f9d8155881c133215df768a70"
    assert details["question_vectors_embedded_now"] == 1 and details["device"] == "cpu"

    info = report["diagnostics"]["rerank"]
    latency = info["added_latency_seconds"]
    assert latency["n"] == 1 and 0.0 <= latency["median"] <= latency["slowest"]
    assert latency["mean"] == latency["median"] == latency["slowest"]  # one question
    assert list(info["added_latency_by_question"]) == ["g-1"]
    assert info["peak_memory_limit_mb"] == 2000
    assert info["model_load_seconds"] >= 0.0
    if info["peak_memory_bytes"] is not None:  # psutil is installed with the reranker group
        assert info["peak_memory_mb"] == pytest.approx(
            info["peak_memory_bytes"] / 1e6, abs=0.05
        )  # one decimal
        assert info["peak_memory_bytes"] > 10_000_000
    assert "added latency per question" in out and "peak memory" in out
    assert "keyword_only" not in report["diagnostics"]


def test_vector_and_hybrid_runs_never_load_the_reranker(hybrid_corpus, tmp_path) -> None:
    def forbidden():
        raise AssertionError("the reranker must not be loaded")

    hybrid_corpus.monkeypatch.setattr(run_module, "load_reranker", forbidden)
    assert main(retrieval_args(tmp_path, "--yes")) == 0
    assert main(hybrid_args(tmp_path)) == 0


def test_a_rerank_run_is_for_retrieval_only_runs_of_the_naive_pipeline(tmp_path) -> None:
    for extra in (
        ["--pipeline", "naive", "--yes"],  # a paid run
        ["--pipeline", "stub", "--retrieval-only"],
    ):
        with pytest.raises(SystemExit):
            main([*extra, "--retrieval", "rerank", "--out-dir", str(tmp_path)])


def test_a_reranker_that_cannot_be_loaded_stops_the_run_cleanly(
    hybrid_corpus, tmp_path, capsys
) -> None:
    def unavailable():
        raise RerankerUnavailable("the model is not in the local cache")

    hybrid_corpus.monkeypatch.setattr(run_module, "load_reranker", unavailable)
    assert main(rerank_args(tmp_path)) == 2
    out = capsys.readouterr().out
    assert "reranker" in out and "not in the local cache" in out
    assert list(tmp_path.glob("*_naive-rerank-retrieval-only.json")) == []


def test_a_rerank_run_saves_and_prints_no_question_or_passage_text(
    reranking, tmp_path, capsys
) -> None:
    assert main(rerank_args(tmp_path)) == 0
    out = capsys.readouterr().out
    saved = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json"))
    assert KEYWORD_WORD not in out and KEYWORD_WORD not in saved
    assert "filler page" not in saved and "section says something" not in saved


def test_the_vector_default_and_its_cache_key_are_untouched_by_the_rerank_option() -> None:
    settings = Settings(_env_file=None)
    assert run_module.build_parser().parse_args([]).retrieval == "vector"
    assert "rerank" in run_module.RETRIEVALS and run_module.RETRIEVALS[0] == "vector"
    parts = run_module.naive_key_parts(settings, "eval-golden", 5)
    assert "retrieval" not in parts and set(parts) == {
        "pipeline",
        "workspace",
        "answer_model",
        "reasoning_effort",
        "embedding_model",
        "k",
        "prompt_version",
        "system_prompt_sha256",
    }


def test_the_latency_summary_gives_the_median_the_slowest_and_the_mean() -> None:
    summary = run_module.latency_summary([3.0, 1.0, 2.0, 10.0])
    assert summary == {"n": 4, "median": 2.5, "slowest": 10.0, "mean": 4.0}
    assert run_module.latency_summary([]) == {"n": 0, "median": None, "slowest": None, "mean": None}


def test_peak_memory_is_the_process_peak_from_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    needs_package("psutil")
    measured = run_module.peak_memory()
    assert measured["peak_memory_bytes"] > 10_000_000
    assert measured["peak_memory_source"].startswith("psutil")
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)  # as if it were not installed
    missing = run_module.peak_memory()
    assert missing == {"peak_memory_bytes": None, "peak_memory_source": "unavailable"}


# --- --embedding-model: retrieval-only runs with the large model's vectors ------------------------

LARGE = LARGE_EMBEDDING_MODEL
LARGE_FILE = "*_naive-text-embedding-3-large-1536-retrieval-only.json"


def add_large_rows(session, *, workspaces=("eval-golden", "eval-financebench")) -> None:
    """Large-model rows beside the small ones, on pages the small rows do not have."""
    for workspace in workspaces:
        store_chunks(
            session,
            workspace=workspace,
            document="docX",
            model=LARGE,
            chunks=[(unit(0), [5], "LARGE-A secret text"), (blend(0, 1, 0.8), [6], "LARGE-B")],
        )


def large_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob(LARGE_FILE))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def cache_rows(engine, model: str) -> int:
    with engine.connect() as connection:
        return connection.scalar(
            sql("SELECT count(*) FROM embedding_cache WHERE embedding_model = :m"), {"m": model}
        )


def test_the_embedding_model_defaults_to_the_small_one_and_unknown_names_are_refused(
    tmp_path,
) -> None:
    args = run_module.build_parser().parse_args([])
    assert args.embedding_model == EMBEDDING_MODEL == "text-embedding-3-small"
    parsed = run_module.build_parser().parse_args(["--embedding-model", LARGE])
    assert parsed.embedding_model == "text-embedding-3-large@1536"
    with pytest.raises(SystemExit):
        main(["--embedding-model", "text-embedding-3-large", "--out-dir", str(tmp_path)])


def test_a_large_model_run_searches_only_the_large_rows_with_its_own_question_vectors(
    retrieval, tmp_path
) -> None:
    add_large_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes")) == 0  # the small model first
    small = retrieval_report(tmp_path)
    assert FakeEmbedder.sent == 4 and cache_rows(retrieval.engine, EMBEDDING_MODEL) == 4

    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE)) == 0
    large = large_report(tmp_path)
    assert FakeEmbedder.sent == 8  # the small vectors were not reused for the large model
    assert (
        cache_rows(retrieval.engine, LARGE) == 4
        and cache_rows(retrieval.engine, EMBEDDING_MODEL) == 4
    )

    details = large["run"]["pipeline_details"]
    assert details["embedding_model"] == LARGE and details["retrieval"] == "vector"
    assert details["question_vectors_stored_before"] == 0
    assert details["question_vectors_embedded_now"] == 4
    assert details["spent_this_run_usd"] == pytest.approx(24 * 0.13 / 1_000_000, rel=1e-6)
    pages = {p for r in large["results"] for c in r["retrieved"] for p in c["pages"]}
    assert pages == {5, 6}  # only the large rows
    small_pages = {p for r in small["results"] for c in r["retrieved"] for p in c["pages"]}
    assert small_pages == {1, 2}  # and the small run saw only the small rows
    assert small["run"]["pipeline_details"]["embedding_model"] == EMBEDDING_MODEL


def test_a_second_large_run_sends_nothing(retrieval, tmp_path, capsys) -> None:
    add_large_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE)) == 0
    capsys.readouterr()
    sent = FakeEmbedder.sent
    assert main(retrieval_args(tmp_path, "--embedding-model", LARGE)) == 0  # no --yes needed
    assert FakeEmbedder.sent == sent
    assert "nothing was sent to OpenAI" in capsys.readouterr().out
    assert large_report(tmp_path)["run"]["pipeline_details"]["question_vectors_embedded_now"] == 0


def test_the_missing_question_vectors_are_priced_with_the_large_models_price(
    retrieval, tmp_path, capsys
) -> None:
    add_large_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--embedding-model", LARGE)) == 2  # no --yes
    out = capsys.readouterr().out
    assert "4 of 4 question vectors are not stored yet (text-embedding-3-large@1536)" in out
    tokens = int(out.split("would send ")[1].split(" tokens")[0].replace(",", ""))
    assert f"about ${tokens * 0.13 / 1_000_000:.6f}" in out  # $0.13 per million, not $0.02
    assert FakeEmbedder.sent == 0 and list(tmp_path.iterdir()) == []


def test_the_report_names_the_model_the_api_reported_and_the_cost_per_question(
    retrieval, tmp_path
) -> None:
    add_large_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE)) == 0
    details = large_report(tmp_path)["run"]["pipeline_details"]
    assert details["embedding_model_reported_by_api"] == ["text-embedding-3-large"]
    assert details["question_tokens_mean"] > 0
    assert details["embedding_cost_per_question_usd"] == pytest.approx(
        details["question_tokens_mean"] * 0.13 / 1_000_000, rel=1e-3
    )
    assert (
        main(retrieval_args(tmp_path, "--yes")) == 0
    )  # the small model: the same figures, its price
    small = retrieval_report(tmp_path)["run"]["pipeline_details"]
    assert small["embedding_cost_per_question_usd"] == pytest.approx(
        small["question_tokens_mean"] * 0.02 / 1_000_000, rel=1e-3
    )
    assert small["embedding_model_reported_by_api"] == []


def test_large_model_score_files_never_share_a_name_with_the_small_baseline(
    retrieval, tmp_path
) -> None:
    add_large_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE)) == 0
    (path,) = tmp_path.glob("*.json")
    assert path.name.endswith("_naive-text-embedding-3-large-1536-retrieval-only.json")
    assert not fnmatch.fnmatch(path.name, "*_golden+financebench_naive-retrieval-only.json")
    assert not fnmatch.fnmatch(path.name, "*_naive-retrieval-only.json")


def test_the_hybrid_and_rerank_searches_use_the_chosen_models_rows_too(retrieval, tmp_path) -> None:
    add_large_rows(retrieval.session)
    retrieval.monkeypatch.setattr(run_module, "load_reranker", lambda: ScriptedReranker())
    for extra in (["--retrieval", "hybrid"], ["--retrieval", "rerank"]):
        assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE, *extra)) == 0
        report = json.loads(
            sorted(tmp_path.glob(f"*{extra[1]}*retrieval-only.json"))[-1].read_text("utf-8")
        )
        pages = {p for r in report["results"] for c in r["retrieved"] for p in c["pages"]}
        assert pages == {5, 6}, extra


def test_a_non_default_embedding_model_is_for_retrieval_only_runs(tmp_path) -> None:
    for extra in (
        ["--pipeline", "naive", "--yes"],  # a paid run
        ["--pipeline", "naive", "--dry-run"],
        ["--pipeline", "stub"],
    ):
        with pytest.raises(SystemExit):
            main([*extra, "--embedding-model", LARGE, "--out-dir", str(tmp_path)])


# --- the workspace check: a workspace is "stored" for a model only if it has that model's rows ----


def test_a_workspace_with_only_large_rows_is_not_stored_for_the_small_model(
    naive, tmp_path, capsys
) -> None:
    naive.session.execute(delete(Chunk).where(Chunk.workspace_id == "eval-financebench"))
    naive.session.commit()
    add_large_rows(naive.session, workspaces=("eval-financebench",))
    assert main(naive_args(tmp_path, "--yes")) == 2  # a paid run searches the small model
    assert "No documents are stored in workspace 'eval-financebench'" in capsys.readouterr().out
    assert FakeAnswerLLM.calls == 0 and FakeEmbedder.built == 0
    assert main(retrieval_args(tmp_path, "--yes")) == 2  # so does a small retrieval-only run
    assert "No documents are stored in workspace 'eval-financebench'" in capsys.readouterr().out


def test_a_large_run_needs_large_rows_in_every_workspace_and_says_what_to_run(
    naive, tmp_path, capsys
) -> None:
    add_large_rows(naive.session, workspaces=("eval-golden",))  # financebench has none
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", LARGE)) == 2
    out = capsys.readouterr().out
    assert "No documents are stored in workspace 'eval-financebench'" in out
    assert "text-embedding-3-large@1536" in out and "eval.reembed" in out
    assert FakeEmbedder.sent == 0 and list(tmp_path.iterdir()) == []


# --- --embedding-model text-embedding-3-small+meta-v1: the labelled chunks, the plain questions ---

META = META_EMBEDDING_MODEL
META_FILE = "*_naive-text-embedding-3-small-meta-v1-retrieval-only.json"


def add_meta_rows(session, *, workspaces=("eval-golden", "eval-financebench")) -> None:
    """Rows of the labelled variant beside the small ones, on pages the small rows do not have."""
    for workspace in workspaces:
        store_chunks(
            session,
            workspace=workspace,
            document="docX",
            model=META,
            chunks=[(unit(0), [7], "META-A secret text"), (blend(0, 1, 0.8), [8], "META-B")],
        )


def meta_report(tmp_path: Path) -> dict:
    newest = sorted(tmp_path.glob(META_FILE))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def test_the_labelled_variant_is_a_choice_of_the_embedding_model() -> None:
    parsed = run_module.build_parser().parse_args(["--embedding-model", META])
    assert parsed.embedding_model == "text-embedding-3-small+meta-v1"
    assert META in run_module.EMBEDDING_MODELS


def test_a_labelled_run_searches_only_the_labelled_rows_with_the_baselines_question_vectors(
    retrieval, tmp_path
) -> None:
    add_meta_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes")) == 0  # the baseline first: 4 small vectors
    small = retrieval_report(tmp_path)
    sent, built, models = FakeEmbedder.sent, FakeEmbedder.built, list(FakeEmbedder.models)

    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", META)) == 0
    labelled = meta_report(tmp_path)
    assert (FakeEmbedder.sent, FakeEmbedder.built) == (sent, built)  # nothing was embedded
    assert FakeEmbedder.models == models  # no embedder was even built for the labelled name
    details = labelled["run"]["pipeline_details"]
    assert details["embedding_model"] == META
    assert details["question_model"] == EMBEDDING_MODEL  # the questions are the baseline's
    assert details["question_vectors_stored_before"] == 4
    assert details["question_vectors_embedded_now"] == 0
    assert details["spent_this_run_usd"] == 0.0
    pages = {p for r in labelled["results"] for c in r["retrieved"] for p in c["pages"]}
    assert pages == {7, 8}  # only the labelled rows
    small_pages = {p for r in small["results"] for c in r["retrieved"] for p in c["pages"]}
    assert small_pages == {1, 2}
    assert cache_rows(retrieval.engine, META) == 0  # no question vector under the labelled name
    assert cache_rows(retrieval.engine, EMBEDDING_MODEL) == 4


def test_missing_question_vectors_are_made_and_priced_with_the_plain_small_model(
    retrieval, tmp_path, capsys
) -> None:
    add_meta_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--embedding-model", META)) == 2  # no --yes: it stops
    out = capsys.readouterr().out
    assert f"4 of 4 question vectors are not stored yet ({EMBEDDING_MODEL})" in out
    tokens = int(out.split("would send ")[1].split(" tokens")[0].replace(",", ""))
    assert f"about ${tokens * 0.02 / 1_000_000:.6f}" in out  # the small model's price
    assert FakeEmbedder.sent == 0

    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", META)) == 0
    assert FakeEmbedder.models == [EMBEDDING_MODEL]  # built for the small model, never META
    assert cache_rows(retrieval.engine, EMBEDDING_MODEL) == 4
    assert cache_rows(retrieval.engine, META) == 0


def test_the_labelled_run_has_its_own_file_name(retrieval, tmp_path) -> None:
    add_meta_rows(retrieval.session)
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", META)) == 0
    (path,) = tmp_path.glob("*.json")
    assert path.name.endswith("_naive-text-embedding-3-small-meta-v1-retrieval-only.json")
    assert not fnmatch.fnmatch(path.name, "*_golden+financebench_naive-retrieval-only.json")


def test_a_labelled_run_needs_labelled_rows_and_says_what_to_run(naive, tmp_path, capsys) -> None:
    add_meta_rows(naive.session, workspaces=("eval-golden",))  # financebench has none
    assert main(retrieval_args(tmp_path, "--yes", "--embedding-model", META)) == 2
    out = capsys.readouterr().out
    assert "No documents are stored in workspace 'eval-financebench'" in out
    assert "text-embedding-3-small+meta-v1" in out and "eval.reembed --variant meta" in out
    assert FakeEmbedder.sent == 0 and list(tmp_path.iterdir()) == []


def test_rows_of_the_labelled_variant_do_not_make_a_workspace_stored_for_the_small_model(
    naive, tmp_path, capsys
) -> None:
    naive.session.execute(delete(Chunk).where(Chunk.workspace_id == "eval-financebench"))
    naive.session.commit()
    add_meta_rows(naive.session, workspaces=("eval-financebench",))
    assert main(naive_args(tmp_path, "--yes")) == 2  # a paid run searches the small model
    assert "No documents are stored in workspace 'eval-financebench'" in capsys.readouterr().out
    assert FakeAnswerLLM.calls == 0


def test_the_labelled_variant_is_for_retrieval_only_runs(tmp_path) -> None:
    for extra in (["--pipeline", "naive", "--yes"], ["--pipeline", "stub"]):
        with pytest.raises(SystemExit):
            main([*extra, "--embedding-model", META, "--out-dir", str(tmp_path)])


# --- the baseline as a graph ---------------------------------------------------------------------


def graph_question(qid="fb-1", unanswerable=False):
    return EvalQuestion(
        id=qid,
        dataset="financebench",
        document="DOC",
        question="What was it?",
        expected_answer=None if unanswerable else "42",
        pages=[] if unanswerable else [3],
        type="unanswerable" if unanswerable else "single_fact",
    )


def test_the_graph_uses_the_naive_cache_key_while_every_new_step_is_off():
    settings = Settings(_env_file=None)
    parts = run_module.graph_key_parts(settings, "eval-golden", GraphSettings())
    assert parts == run_module.naive_key_parts(settings, "eval-golden", 5)
    assert parts["pipeline"] == "naive"
    assert GraphSettings().steps == frozenset()  # no step is on by default


@pytest.mark.parametrize("step", NEW_STEPS)
def test_a_new_step_never_keeps_the_naive_cache_label(step):
    """The guard: a step switched on while the key still says "naive" would be served row 1's
    saved answers, and the graph would look unchanged when it is not."""
    settings = Settings(_env_file=None)
    on = GraphSettings(steps=frozenset({step}))
    parts = run_module.graph_key_parts(settings, "eval-golden", on)
    assert parts["pipeline"] != "naive"
    assert parts != run_module.naive_key_parts(settings, "eval-golden", 5)
    q = "What was it?"
    assert answer_cache_key(parts, "fp", q) != answer_cache_key(
        run_module.graph_key_parts(settings, "eval-golden", GraphSettings()), "fp", q
    )


def test_the_refusing_llm_never_answers_and_stops_the_run():
    llm = run_module.RefusingLLM("gpt-6.1-terra")
    with pytest.raises(run_module.PaidCallRefused):
        llm.generate("system", "user")
    assert llm.calls == 1
    assert issubclass(run_module.PaidCallRefused, BudgetExceeded)  # evaluate() stops, not records


def test_the_stored_vector_embedder_gives_stored_vectors_only():
    embedder = run_module.StoredVectorEmbedder({text_sha256("known"): unit(0)})
    assert embedder.embed_batch(["known"]).vectors == [unit(0)]
    assert embedder.embed_batch(["known"]).billed_tokens == 0
    with pytest.raises(run_module.PaidCallRefused):
        embedder.embed_batch(["unknown"])
    assert embedder.misses == 1


def test_judge_keys_are_the_ones_the_harness_and_the_judge_fix_made():
    q = graph_question()
    keys = run_module.judge_keys(q, "It was 42.", False, ["P1", "P2"], "gpt-6-luna", "none")
    assert keys == {
        "v1": cache_key("gpt-6-luna", "none", q.question, "42", "It was 42."),
        "v2": cache_key_v2("gpt-6-luna", "none", q.question, "42", "It was 42."),
        "f1": faithfulness_cache_key("gpt-6-luna", "none", ["P1", "P2"], "It was 42."),
        "f2": faithfulness_cache_key_f2(
            "gpt-6-luna", "none", q.question, ["P1", "P2"], "It was 42."
        ),
    }
    assert run_module.judge_keys(q, "I don't know.", True, ["P1"], "gpt-6-luna", "none") == {}
    unanswerable = graph_question(unanswerable=True)
    assert set(run_module.judge_keys(unanswerable, "x", False, ["P"], "m", "none")) == {"f1", "f2"}


def row1_entry(qid="fb-1", **changes):
    entry = {
        "id": qid,
        "answer_text": "It was 42.",
        "abstained": False,
        "retrieved": [
            {"document": "DOC", "pages": [3], "rank": 1, "chunk_id": 11},
            {"document": "DOC", "pages": [4], "rank": 2, "chunk_id": 12},
        ],
        "recall": 1.0,
        "reciprocal_rank": 1.0,
        "error": None,
        "judged": True,
        "correct": True,
        "faithful": False,
    }
    entry.update(changes)
    return entry


def graph_result(qid="fb-1", **changes):
    data = {
        "id": qid,
        "dataset": "financebench",
        "document": "DOC",
        "type": "single_fact",
        "is_unanswerable": False,
        "abstained": False,
        "answer_text": "It was 42.",
        "retrieved": [
            RetrievedChunk(document="DOC", pages=[3], rank=1, chunk_id=11),
            RetrievedChunk(document="DOC", pages=[4], rank=2, chunk_id=12),
        ],
        "recall": 1.0,
        "reciprocal_rank": 1.0,
        "judged": True,
    }
    data.update(changes)
    return run_module.QuestionResult(**data)


def check_a(result=None, row1=None, old=None, new=None, rejudged=None):
    return run_module.compare_answers(
        [result or graph_result()],
        {"fb-1": row1 or row1_entry()},
        {"fb-1": old or {"correct": True, "faithful": False}},
        {"fb-1": new or {"correct": True, "faithful": True}},
        rejudged if rejudged is not None else {"fb-1": {"correct": True, "supported": True}},
    )


def test_check_a_passes_when_everything_matches_row_1():
    assert check_a() == []


@pytest.mark.parametrize(
    ("result", "row1", "old", "new", "field"),
    [
        (graph_result(answer_text="It was 43."), None, None, None, "answer_text"),
        (graph_result(abstained=True), None, None, None, "abstained"),
        (
            graph_result(
                retrieved=[
                    RetrievedChunk(document="DOC", pages=[4], rank=1, chunk_id=12),
                    RetrievedChunk(document="DOC", pages=[3], rank=2, chunk_id=11),
                ]
            ),
            None,
            None,
            None,
            "retrieved",
        ),
        (graph_result(reciprocal_rank=0.5), None, None, None, "reciprocal_rank"),
        (graph_result(error="PaidCallRefused"), None, None, None, "error"),
        (None, None, {"correct": False, "faithful": False}, None, "correct_v1"),
        (None, None, {"correct": True, "faithful": True}, None, "faithful_f1"),
        (None, None, None, {"correct": False, "faithful": True}, "correct_v2"),
        (None, None, None, {"correct": True, "faithful": False}, "supported_f2"),
    ],
)
def test_check_a_finds_any_difference(result, row1, old, new, field):
    assert ("fb-1", field) in check_a(result, row1, old, new)


def test_check_a_finds_a_missing_question():
    differences = run_module.compare_answers([], {"fb-1": row1_entry()}, {}, {}, {})
    assert differences == [("fb-1", "missing")]


def test_check_b_allows_only_the_three_known_questions():
    assert run_module.GRAPH_RETRIEVAL_EXCEPTIONS == {"nist-02", "fb-01488", "fb-00552"}
    row1 = {qid: row1_entry(qid) for qid in ("nist-02", "fb-01488", "fb-1")}
    swapped = [(12, 1), (11, 2)]  # the same chunks in another order
    same = [(11, 1), (12, 2)]
    differing, unexpected = run_module.compare_retrieval(
        {"nist-02": swapped, "fb-01488": swapped, "fb-1": same}, row1
    )
    assert differing == ["fb-01488", "nist-02"] and unexpected == []
    differing, unexpected = run_module.compare_retrieval(
        {"nist-02": same, "fb-01488": same, "fb-1": swapped}, row1
    )
    assert differing == ["fb-1"] and unexpected == ["fb-1"]  # order matters outside the three


def test_check_b_finds_a_changed_chunk_and_a_missing_question():
    row1 = {"fb-1": row1_entry(), "fb-2": row1_entry("fb-2")}
    _, unexpected = run_module.compare_retrieval({"fb-1": [(11, 1), (99, 2)]}, row1)
    assert unexpected == ["fb-1", "fb-2"]


def test_check_c_flags_a_different_prompt_when_the_chunks_match():
    graph = {"a": ("S", "U1"), "b": ("S", "U2"), "c": None}
    old = {"a": ("S", "U1"), "b": ("S", "U2-changed"), "c": None}
    identical, differing, unexpected = run_module.compare_prompts(graph, old, {"a", "b", "c"})
    assert (identical, differing, unexpected) == (2, ["b"], ["b"])
    # A question whose chunks differ (an allowed one) may have a different prompt.
    assert run_module.compare_prompts(graph, old, {"a", "c"})[2] == []


def test_a_cache_miss_is_refused_and_never_reaches_a_model(engine, session, tmp_path):
    """The graph check's wiring: a miss goes to the refusing model and stops the run."""
    sessions = sessionmaker(engine, expire_on_commit=False)
    store_chunks(
        session, workspace="w1", model=EMBEDDING_MODEL, chunks=[(unit(0), [1], "a passage")]
    )
    settings = Settings(_env_file=None)
    run = run_module._GraphRun(
        workspace="w1",
        settings=settings,
        sessions=sessions,
        answers=AnswerCache(tmp_path / "answers.jsonl"),
        vectors={text_sha256("q?"): unit(0)},
        graph_settings=GraphSettings(),
    )
    assert isinstance(run.graph, GraphPipeline) and isinstance(run.cached, CachedPipeline)
    with pytest.raises(run_module.PaidCallRefused):
        run.cached.answer("q?")
    assert run.llm.calls == 1 and run.cached.cache_misses == 1
    assert not (tmp_path / "answers.jsonl").exists()  # read-only: nothing is saved


def test_a_cached_naive_answer_is_found_by_the_graph(engine, session, tmp_path):
    """Same key, same answer: the graph is served row 1's saved answer without any call."""
    sessions = sessionmaker(engine, expire_on_commit=False)
    store_chunks(
        session, workspace="w1", model=EMBEDDING_MODEL, chunks=[(unit(0), [1], "a passage")]
    )
    settings = Settings(_env_file=None)
    answers = AnswerCache(tmp_path / "answers.jsonl")
    key = answer_cache_key(
        run_module.naive_key_parts(settings, "w1", 5),
        corpus_fingerprint(sessions, "w1", EMBEDDING_MODEL),
        "q?",
    )
    answers.put(
        key,
        CachedAnswer(
            text="It was 42.",
            abstained=False,
            chunks=[{"document": "doc", "pages": [1], "rank": 1, "chunk_id": 1}],
            cost_usd=0.004,
            latency_seconds=1.5,
        ),
    )
    run = run_module._GraphRun(
        workspace="w1",
        settings=settings,
        sessions=sessions,
        answers=answers,
        vectors={},
        graph_settings=GraphSettings(),
    )
    answer = run.cached.answer("q?")
    assert answer.text == "It was 42." and [c.text for c in answer.chunks] == ["a passage"]
    assert run.llm.calls == 0 and run.embedder.misses == 0 and run.cached.cache_hits == 1


@pytest.mark.parametrize(
    "extra",
    [["--judge"], ["--judge-dry-run"], ["--limit", "3"], ["--dataset", "golden"]],
)
def test_the_graph_check_refuses_flags_that_do_not_fit(extra):
    with pytest.raises(SystemExit):
        main(["--pipeline", "graph", "--dry-run", *extra])


def test_the_summary_of_a_graph_check_prints(tmp_path, capsys):
    """The score file of a graph check goes through the usual summary printer without a gap."""
    judge_info, pipeline_info = run_module.graph_run_info(
        Settings(_env_file=None),
        GraphSettings(),
        judge_model="gpt-6-luna",
        effort="none",
        judge_hits=476,
        answer_hits=197,
    )
    report = run_module.build_report(
        [graph_result()],
        pipeline_name="graph",
        datasets=["financebench"],
        k=5,
        judge_info=judge_info,
        started=run_module.datetime.now(run_module.UTC),
        pipeline_info=pipeline_info,
    )
    run_module.print_summary(report, tmp_path / "graph.json")
    out = capsys.readouterr().out
    assert "judge: 0 new paid calls, 476 answered from the cache" in out
    assert "answers: 197 reused from the cache, 0 generated now; spent this run: $0.0000" in out
    assert "judge spent this run: $0.0000" in out


# --- row 10: answers with citations -------------------------------------------------------------

ROW10_QUESTIONS = [
    EvalQuestion(
        id="g-1",
        dataset="golden",
        document="docX",
        question="Golden question one?",
        expected_answer="42",
        pages=[1],
        type="single_fact",
    ),
    EvalQuestion(
        id="g-2",
        dataset="golden",
        document="docX",
        question="Golden question BROKEN?",
        expected_answer="7",
        pages=[2],
        type="single_fact",
    ),
    EvalQuestion(
        id="g-u",
        dataset="golden",
        document="docX",
        question="Golden question IDK?",
        expected_answer=None,
        pages=[],
        type="unanswerable",
    ),
    EvalQuestion(
        id="f-1",
        dataset="financebench",
        document="docX",
        question="Finance question one?",
        expected_answer="1",
        pages=[1],
        type="single_fact",
    ),
]


class FakeCitedAnswerLLM:
    """The answer model for row 10 tests: replies in prompt v2's JSON. No network."""

    instances = 0
    calls = 0
    users: list[str] = []
    retries: list[int] = []
    fail_on: str | None = None  # a word in the question that makes the call fail
    cite_source = 1  # the source number every claim cites

    def __init__(self, key, model, effort, max_retries=3) -> None:
        FakeCitedAnswerLLM.instances += 1
        FakeCitedAnswerLLM.retries.append(max_retries)
        self.model = model

    def generate(self, system, user) -> LLMResult:
        raise AssertionError("row 10 must answer through generate_json")

    def generate_json(self, system, user, schema, name) -> LLMResult:
        FakeCitedAnswerLLM.calls += 1
        FakeCitedAnswerLLM.users.append(user)
        if FakeCitedAnswerLLM.fail_on and FakeCitedAnswerLLM.fail_on in user:
            raise LLMError("model call failed: RateLimitError (status 429)")
        if "BROKEN" in user:
            text = '{"answer": "It is 4'  # cut off: a parse failure
        elif "IDK" in user:
            text = json.dumps({"answer": "I don't know.", "claims": []})
        else:
            text = json.dumps(
                {
                    "answer": "It is 42.",
                    "claims": [
                        {"claim": "It is 42.", "source": FakeCitedAnswerLLM.cite_source, "page": 1}
                    ],
                }
            )
        return LLMResult(text=text, input_tokens=4000, output_tokens=60)


JUDGE_SEEN: list[str] = []
JUDGE_RETRIES: list[int] = []
JUDGE_FAILS: list[bool] = [False]


def fake_judge_invoke(model, effort, key, usage, max_retries=2):
    JUDGE_RETRIES.append(max_retries)

    def invoke(system, user):
        if JUDGE_FAILS[0]:
            raise JudgeError("model call failed: APITimeoutError")
        JUDGE_SEEN.append(user)
        usage.input_tokens += 1000
        usage.output_tokens += 50
        return JudgeVerdict(correct=True, reason="fake")

    return invoke


@pytest.fixture
def row10(naive, engine, monkeypatch):
    """The command wired to the test database, stored question vectors and fake models."""
    FakeCitedAnswerLLM.instances = FakeCitedAnswerLLM.calls = 0
    FakeCitedAnswerLLM.users, FakeCitedAnswerLLM.retries = [], []
    FakeCitedAnswerLLM.fail_on = None
    FakeCitedAnswerLLM.cite_source = 1
    JUDGE_SEEN.clear()
    JUDGE_RETRIES.clear()
    JUDGE_FAILS[0] = False
    monkeypatch.setattr(run_module, "OpenAILLM", FakeCitedAnswerLLM)
    monkeypatch.setattr(run_module, "make_openai_invoke", fake_judge_invoke)
    monkeypatch.setattr(
        run_module,
        "load_datasets",
        lambda names: [q for q in ROW10_QUESTIONS if q.dataset in names],
    )
    with engine.begin() as connection:
        connection.execute(sql("TRUNCATE embedding_cache"))
    cache = run_module.EmbeddingCache(sessionmaker(engine, expire_on_commit=False))
    for q in ROW10_QUESTIONS:
        workspace = run_module.WORKSPACES[q.dataset]
        cache.store(workspace, EMBEDDING_MODEL, [(text_sha256(q.question), unit(0), 4)])
    return naive


def row10_args(tmp_path, stage, *extra):
    return [
        "--pipeline",
        "graph",
        "--steps",
        "citation",
        "--stage",
        stage,
        "--out-dir",
        str(tmp_path),
        *extra,
    ]


def row10_baseline_files(tmp_path):
    """Row 1's score file and its v2/f2 verdicts, made up for the test questions."""
    row1 = {
        "results": [{"id": q.id, "is_unanswerable": q.is_unanswerable} for q in ROW10_QUESTIONS]
    }
    rejudged = {"verdicts": {"g-1": {"correct": True, "supported": True}}}
    (tmp_path / "row1.json").write_text(json.dumps(row1), encoding="utf-8")
    (tmp_path / "rejudged.json").write_text(json.dumps(rejudged), encoding="utf-8")
    return [
        "--compare-to",
        str(tmp_path / "row1.json"),
        "--rejudged",
        str(tmp_path / "rejudged.json"),
    ]


def row10_report(tmp_path, stage):
    newest = sorted(tmp_path.glob(f"*_graph-citation-{stage}.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def test_row10_dry_run_counts_and_sends_nothing(row10, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert main(row10_args(out_dir, "pilot", "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "golden: 3 questions, 0 answers in the cache, 3 to pay" in out
    assert "cap $0.35" in out and "nothing was sent" in out
    assert FakeCitedAnswerLLM.instances == 0 and JUDGE_SEEN == []
    assert not out_dir.exists()  # nothing written, not even the spend file
    for q in ROW10_QUESTIONS:
        assert q.question not in out


def test_row10_without_yes_only_shows_the_plan(row10, tmp_path, capsys):
    assert main(row10_args(tmp_path / "out", "pilot")) == 2
    assert "add --yes" in capsys.readouterr().out
    assert FakeCitedAnswerLLM.instances == 0 and JUDGE_SEEN == []


def test_row10_pilot_then_full_run(row10, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert main(row10_args(out_dir, "pilot", "--yes")) == 0
    pilot = row10_report(out_dir, "pilot")
    results = {r["id"]: r for r in pilot["results"]}
    assert set(results) == {"g-1", "g-2", "g-u"}  # the parse failure is kept, never left out
    assert results["g-2"]["parse_failed"] and results["g-2"]["correct"] is False
    assert results["g-2"]["faithful"] is False  # counted in U
    assert results["g-u"]["abstained"] and results["g-1"]["citations"][0]["valid"]
    assert FakeCitedAnswerLLM.calls == 3
    # Only the real answer went to the judge: correctness and faithfulness, v2 and f2.
    assert len(JUDGE_SEEN) == 2
    assert not any("I don't know" in u or '"answer"' in u for u in JUDGE_SEEN)
    scores = pilot["diagnostics"]["row10"]["scores"]
    assert (scores["parse_failures"], scores["u"], scores["cs"]) == (1, 1, 1)
    assert "rule" not in pilot["diagnostics"]["row10"]  # the rule is decided on the full run
    assert pilot["run"]["judge"]["prompt_version"] == "v2"

    assert main(row10_args(out_dir, "full", "--yes", *row10_baseline_files(tmp_path))) == 0
    full = row10_report(out_dir, "full")
    assert FakeCitedAnswerLLM.calls == 4  # the pilot's 3 answers came from the cache
    assert len(JUDGE_SEEN) == 4  # and their verdicts too: only f-1 was judged
    details = full["run"]["pipeline_details"]
    assert (details["cache_hits"], details["cache_misses"]) == (3, 1)
    rule = full["diagnostics"]["row10"]["rule"]
    assert set(rule["checks"]) == {
        "cs",
        "golden_correct",
        "unanswerable_refused",
        "parse_failures",
        "valid_citations",
    }

    ledger = json.loads((out_dir / "row10_spend.json").read_text(encoding="utf-8"))
    pilot_entry, full_entry = ledger["entries"]
    assert pilot_entry["stage"] == "pilot" and full_entry["stage"] == "full"
    assert pilot_entry["answer_calls"] == 3 and full_entry["answer_calls"] == 1
    assert pilot_entry["cost_usd"] == pytest.approx(3 * 0.0043 + 2 * 0.000125)
    assert full_entry["judge_calls"] == 2 and full_entry["judge_cache_hits"] == 2
    out = capsys.readouterr().out
    for q in ROW10_QUESTIONS:
        assert q.question not in out


def test_row10_stops_before_a_call_that_could_pass_the_cap(row10, tmp_path, capsys, monkeypatch):
    # The test tokenizer counts words, so a worst case is about $0.0031 while each fake answer
    # bills $0.0043: a cap of $0.006 leaves room for exactly one answer.
    monkeypatch.setitem(run_module.ROW10_CAPS_USD, "pilot", 0.006)
    out_dir = tmp_path / "out"
    assert main(row10_args(out_dir, "pilot", "--yes")) == 2
    assert "stopped" in capsys.readouterr().out
    assert FakeCitedAnswerLLM.calls == 1 and JUDGE_SEEN == []
    assert list(out_dir.glob("*_graph-citation-pilot.json")) == []  # no score file
    (entry,) = json.loads((out_dir / "row10_spend.json").read_text(encoding="utf-8"))["entries"]
    assert entry["answer_calls"] == 1 and entry["cost_usd"] == pytest.approx(0.0043)
    # A rerun counts what was already spent: it stops before paying again.
    assert main(row10_args(out_dir, "pilot", "--yes")) == 2
    assert FakeCitedAnswerLLM.calls == 1


def test_the_capped_answer_model_refuses_before_sending():
    class Inner:
        model = "gpt-6.1-terra"
        sent = 0

        def generate_json(self, system, user, schema, name):
            Inner.sent += 1
            return LLMResult(text="{}", input_tokens=10, output_tokens=10)

    llm = run_module.CappedAnswerLLM(Inner(), WordEncoder(), cap_usd=0.00305, spent_before=0.0)
    # Worst case: 2 words in x $1/M + 600 out x $5/M = $0.003002. The first call fits; it bills
    # $0.00006, and $0.00006 + $0.003002 would pass $0.00305, so the second is refused.
    llm.generate_json("s", "u", {}, "n")
    assert Inner.sent == 1
    with pytest.raises(BudgetExceeded):
        llm.generate_json("s", "u", {}, "n")  # spent + worst case would pass the cap
    assert Inner.sent == 1


def test_judge_cited_never_sends_idk_or_a_parse_failure():
    class Judge:
        sent: list[str] = []

        def grade(self, question, reference, answer):
            Judge.sent.append(answer)
            return JudgeVerdict(correct=True, reason="r")

        def check_faithfulness(self, question, passages, answer):
            Judge.sent.append(answer)
            return JudgeVerdict(correct=True, reason="r")

    chunk = RetrievedChunk(document="docX", pages=[1], rank=1, chunk_id=1, text="passage")
    questions = {q.id: q for q in ROW10_QUESTIONS}
    results = [
        graph_result("g-1", answer_text="It is 42.", retrieved=[chunk]),
        graph_result("g-2", answer_text='{"answer": "It', parse_failed=True, retrieved=[chunk]),
        graph_result("g-u", answer_text="I don't know.", abstained=True, retrieved=[chunk]),
    ]
    run_module.judge_cited(results, questions, Judge())
    assert Judge.sent == ["It is 42.", "It is 42."]
    failed = results[1]
    assert (failed.judged, failed.correct, failed.faithful) == (False, False, False)


def test_the_citation_key_carries_prompt_v2_and_the_schema():
    settings = Settings(_env_file=None)
    parts = run_module.graph_key_parts(
        settings, "eval-golden", GraphSettings(steps=frozenset({"citation"}))
    )
    naive = run_module.naive_key_parts(settings, "eval-golden", 5)
    assert parts["pipeline"] == "graph+citation" and parts["steps"] == ["citation"]
    assert parts["prompt_version"] == "v2" != naive["prompt_version"]
    assert parts["system_prompt_sha256"] != naive["system_prompt_sha256"]
    assert parts["answer_schema_sha256"] == run_module.answer_schema_sha256()
    assert answer_cache_key(parts, "fp", "q?") != answer_cache_key(naive, "fp", "q?")


def test_row10_baseline_counts_correct_and_supported(tmp_path):
    row10_baseline_files(tmp_path)
    baseline = run_module.row10_baseline_cs(tmp_path / "row1.json", tmp_path / "rejudged.json")
    assert baseline == {"g-1": True, "g-2": False, "f-1": False}  # unanswerable left out


@pytest.mark.parametrize(
    "args",
    [
        ["--pipeline", "graph", "--steps", "verify", "--stage", "pilot"],
        ["--pipeline", "graph", "--steps", "citation"],
        ["--pipeline", "naive", "--stage", "pilot"],
        ["--pipeline", "graph", "--steps", "citation", "--stage", "pilot", "--judge"],
        ["--pipeline", "graph", "--steps", "citation", "--stage", "pilot", "--limit", "2"],
    ],
)
def test_row10_refuses_flags_that_do_not_fit(args):
    with pytest.raises(SystemExit):
        main(args)


def test_row10_sends_every_call_once_with_no_client_retries(row10, tmp_path):
    assert main(row10_args(tmp_path / "out", "pilot", "--yes")) == 0
    assert FakeCitedAnswerLLM.retries == [0] and JUDGE_RETRIES == [0]


def test_an_answer_api_error_stops_row10_and_is_not_cached_or_a_parse_failure(
    row10, tmp_path, capsys
):
    """An HTTP error, a rejected schema, a timeout or a rate limit all reach the run as LLMError."""
    FakeCitedAnswerLLM.fail_on = "BROKEN"  # the second golden question's call fails
    out_dir = tmp_path / "out"
    assert main(row10_args(out_dir, "pilot", "--yes")) == 2
    out = capsys.readouterr().out
    assert "stopped: answer model error: model call failed: RateLimitError (status 429)" in out
    assert FakeCitedAnswerLLM.calls == 2  # the failed call was sent once, never again
    assert JUDGE_SEEN == []  # the run stopped before the judge
    assert list(out_dir.glob("*_graph-citation-pilot.json")) == []  # no score file
    rows = (out_dir / "answer_cache.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1  # only the answer before the error is saved
    assert not any(json.loads(r).get("parse_failed") for r in rows)
    (entry,) = json.loads((out_dir / "row10_spend.json").read_text(encoding="utf-8"))["entries"]
    assert entry["answer_calls"] == 1  # the failed call billed nothing


def test_a_judge_api_error_stops_row10(row10, tmp_path, capsys):
    JUDGE_FAILS[0] = True
    out_dir = tmp_path / "out"
    assert main(row10_args(out_dir, "pilot", "--yes")) == 2
    assert "stopped: judge error: model call failed: APITimeoutError" in capsys.readouterr().out
    assert list(out_dir.glob("*_graph-citation-pilot.json")) == []
    assert JUDGE_RETRIES == [0]


def test_evaluate_can_stop_on_the_first_error():
    questions = [graph_question("fb-1"), graph_question("fb-2")]

    class Failing:
        name = "failing"
        calls = 0

        def answer(self, question):
            Failing.calls += 1
            raise LLMError("model call failed: APIConnectionError")

    with pytest.raises(LLMError):
        evaluate(Failing(), questions, 5, None, stop_on_error=True)
    assert Failing.calls == 1
    recorded = evaluate(Failing(), questions, 5, None)  # the default records and goes on
    assert [r.error for r in recorded] == ["LLMError", "LLMError"]


# --- row 12 control: ten passages ----------------------------------------------------------------


def ten_hits(n=10):
    from src.retrieval.vector import SearchHit

    return [
        SearchHit(
            chunk_id=100 + r,
            document="DOC",
            pages=(r,),
            text=f"Passage {r} says 1{r}.",
            distance=r / 100,
            rank=r,
        )
        for r in range(1, n + 1)
    ]


def test_the_control_prompt_labels_sources_1_to_10_with_the_v2_system_prompt():
    from src.generation.answer import SYSTEM_PROMPT_V2, build_prompt_v2

    system, user = build_prompt_v2("What?", ten_hits())
    assert system == SYSTEM_PROMPT_V2  # prompt v2, byte for byte
    labels = [line for line in user.splitlines() if line.startswith("[Source ")]
    assert labels == [f"[Source {r}: DOC, page {r}]" for r in range(1, 11)]
    assert user.endswith("\n\nQuestion: What?")


@pytest.mark.parametrize(
    ("source", "shown", "valid"), [(7, 10, True), (10, 10, True), (11, 10, False), (7, 5, False)]
)
def test_a_citation_is_valid_only_if_its_source_was_shown(source, shown, valid):
    from src.generation.answer import cite

    (c,) = cite([("It is 17.", source, 7)], ten_hits(shown))
    assert c.valid is valid
    assert c.chunk_id == (100 + source if valid else None)


def test_the_control_cache_key_holds_the_number_of_passages():
    settings = Settings(_env_file=None)
    row10 = run_module.graph_key_parts(
        settings, "eval-golden", GraphSettings(steps=frozenset({"citation"}))
    )
    control = run_module.graph_key_parts(
        settings, "eval-golden", GraphSettings(k=10, steps=frozenset({"citation"}))
    )
    assert (row10["pipeline"], row10["k"]) == ("graph+citation", 5)
    assert (control["pipeline"], control["k"]) == ("graph+citation+k10", 10)
    assert control["prompt_version"] == row10["prompt_version"] == "v2"
    assert control["system_prompt_sha256"] == row10["system_prompt_sha256"]


@pytest.fixture
def control(row10, engine, session):
    """Row 10's test wiring, with 10 more chunks per workspace so that 10 passages exist."""
    for workspace in ("eval-golden", "eval-financebench"):
        store_chunks(
            session,
            workspace=workspace,
            document="docX",
            model=EMBEDDING_MODEL,
            chunks=[(blend(0, 2, 0.79 - j / 100), [3 + j], f"More text {j}.") for j in range(10)],
        )
    return row10


def control_args(tmp_path, stage, *extra):
    return row10_args(tmp_path, stage, "-k", "10", *extra)


def control_report(tmp_path, stage):
    newest = sorted(tmp_path.glob(f"*_graph-citation-k10-{stage}.json"))[-1]
    return json.loads(newest.read_text(encoding="utf-8"))


def control_baseline_file(tmp_path):
    """Row 10's full run, made up for the test questions: g-1 and f-1 correct and supported."""
    results = []
    for q in ROW10_QUESTIONS:
        ok = q.id in {"g-1", "f-1"}
        results.append(
            {
                "id": q.id,
                "dataset": q.dataset,
                "document": q.document,
                "type": q.type,
                "is_unanswerable": q.is_unanswerable,
                "abstained": q.is_unanswerable,
                "answer_text": "",
                "retrieved": [],
                "correct": None if q.is_unanswerable else ok,
                "faithful": ok if not q.is_unanswerable else None,
            }
        )
    path = tmp_path / "row10_full.json"
    path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return path


def test_the_control_dry_run_counts_ten_passages_and_sends_nothing(control, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert main(control_args(out_dir, "pilot", "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "row 12 control (ten passages), stage pilot: 3 questions, 10 passages each" in out
    assert "cap $0.65" in out and "nothing was sent" in out
    assert FakeCitedAnswerLLM.instances == 0 and JUDGE_SEEN == []
    assert not out_dir.exists()
    baseline = str(control_baseline_file(tmp_path))  # the real one is not in the repository
    assert main(control_args(out_dir, "full", "--dry-run", "--row10-file", baseline)) == 0
    assert "cap $2.00" in capsys.readouterr().out


def test_the_control_pilot_then_full_run(control, tmp_path, capsys, monkeypatch):
    out_dir = tmp_path / "out"
    # Row 10's answers are in the cache first: none may be served to the control.
    assert main(row10_args(out_dir, "pilot", "--yes")) == 0
    assert FakeCitedAnswerLLM.calls == 3
    FakeCitedAnswerLLM.cite_source = 7
    capsys.readouterr()

    assert main(control_args(out_dir, "pilot", "--yes")) == 0
    out = capsys.readouterr().out
    assert FakeCitedAnswerLLM.calls == 6  # three new answers: nothing came from row 10's cache
    pilot = control_report(out_dir, "pilot")
    assert pilot["run"]["pipeline_details"]["cache_label"] == "graph+citation+k10"
    # The answer model saw 10 sources; the judge's support check saw the same 10 passages.
    assert FakeCitedAnswerLLM.users[-1].count("[Source ") == 10
    assert "[Source 10: docX, page 10]" in FakeCitedAnswerLLM.users[-1]
    faith = [u for u in JUDGE_SEEN[2:] if "<passage number=" in u]
    assert faith and all(u.count("<passage number=") == 10 for u in faith)
    results = {r["id"]: r for r in pilot["results"]}
    assert len(results["g-1"]["retrieved"]) == 10
    (citation,) = results["g-1"]["citations"]
    assert citation["source"] == 7 and citation["valid"]
    diag = pilot["diagnostics"]["row12_control"]
    assert diag["cites_rank_6_to_10"] == {"answers_given": 1, "citing": 1, "share": 1.0}
    assert diag["passages"] == {"answer_model": 10, "judge_support": 10, "row10": 5}
    assert diag["recall"] == {"n": 2, "recall@5": 1.0, "recall@10": 1.0}
    # The test data are tiny: 1 of 2 golden correct, 1 of 1 unanswerable refused.
    assert diag["pilot_breaks"] == ["golden_correct", "unanswerable_refused"]
    assert "rule" not in diag
    assert "support (faithfulness, U, CS) was judged against the 10 passages" in out
    assert "the row cannot pass, it already breaks: golden_correct" in out

    baseline = control_baseline_file(tmp_path)
    assert main(control_args(out_dir, "full", "--yes", "--row10-file", str(baseline))) == 0
    out = capsys.readouterr().out
    full = control_report(out_dir, "full")
    rule = full["diagnostics"]["row12_control"]["rule"]
    assert set(rule["checks"]) == {
        "cs",
        "golden_correct",
        "unanswerable_refused",
        "parse_failures",
        "valid_citations",
        "cost_and_latency",
        "correct",
    }
    assert "correct_change" in rule and "correct change (reported only)" in out
    # Its own spend file, its own stages; row 10's ledger holds row 10's pilot only.
    ledger = json.loads((out_dir / "row12_control_spend.json").read_text(encoding="utf-8"))
    assert [e["stage"] for e in ledger["entries"]] == ["pilot", "full"]
    assert ledger["caps_usd"] == {"pilot": 0.65, "full": 2.00}
    row10_ledger = json.loads((out_dir / "row10_spend.json").read_text(encoding="utf-8"))
    assert [e["stage"] for e in row10_ledger["entries"]] == ["pilot"]
    for q in ROW10_QUESTIONS:
        assert q.question not in out


def test_the_control_full_run_reads_row_10_before_any_call(control, tmp_path):
    with pytest.raises(FileNotFoundError):
        main(control_args(tmp_path / "out", "full", "--yes", "--row10-file", str(tmp_path / "x")))
    assert FakeCitedAnswerLLM.calls == 0


def test_the_control_stops_before_a_call_that_could_pass_its_cap(
    control, tmp_path, capsys, monkeypatch
):
    # Word-counted worst case about $0.0031; each fake answer bills $0.0043: room for one.
    monkeypatch.setitem(run_module.ROW12C_CAPS_USD, "pilot", 0.006)
    out_dir = tmp_path / "out"
    assert main(control_args(out_dir, "pilot", "--yes")) == 2
    assert "stopped" in capsys.readouterr().out
    assert FakeCitedAnswerLLM.calls == 1 and JUDGE_SEEN == []
    assert list(out_dir.glob("*_graph-citation-k10-pilot.json")) == []
    (entry,) = json.loads((out_dir / "row12_control_spend.json").read_text("utf-8"))["entries"]
    assert entry["answer_calls"] == 1
    assert main(control_args(out_dir, "pilot", "--yes")) == 2  # a rerun counts what was spent
    assert FakeCitedAnswerLLM.calls == 1


def test_an_api_error_stops_the_control(control, tmp_path, capsys):
    FakeCitedAnswerLLM.fail_on = "BROKEN"
    out_dir = tmp_path / "out"
    assert main(control_args(out_dir, "pilot", "--yes")) == 2
    assert "stopped: answer model error" in capsys.readouterr().out
    assert FakeCitedAnswerLLM.calls == 2 and FakeCitedAnswerLLM.retries == [0]
    assert list(out_dir.glob("*_graph-citation-k10-pilot.json")) == []


def test_only_5_and_10_passages_have_a_cited_row(control, tmp_path, capsys):
    assert main(row10_args(tmp_path / "out", "pilot", "-k", "7", "--dry-run")) == 2
    assert "row 12 control a k of 10" in capsys.readouterr().out


def test_the_v3_cache_key_names_prompt_v3_and_leaves_the_v2_key_unchanged():
    settings = Settings(_env_file=None)
    cited = frozenset({"citation"})
    v2 = run_module.graph_key_parts(settings, "eval-golden", GraphSettings(k=10, steps=cited))
    v3 = run_module.graph_key_parts(
        settings, "eval-golden", GraphSettings(k=10, steps=cited, prompt_version="v3")
    )
    assert v2 == {**v2, "pipeline": "graph+citation+k10", "prompt_version": "v2"}
    assert (v3["pipeline"], v3["prompt_version"]) == ("graph+citation+k10+v3", "v3")
    assert v3["system_prompt_sha256"] != v2["system_prompt_sha256"]
    assert answer_cache_key(v3, "fp", "q?") != answer_cache_key(v2, "fp", "q?")
