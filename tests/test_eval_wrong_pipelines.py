import re
from pathlib import Path

import pytest

from eval.datasets import load_datasets
from eval.judge_base import JudgeVerdict
from eval.metrics import summarize
from eval.run import build_pipeline, evaluate, main
from eval.stub import (
    ABSTAIN_TEXT,
    OraclePipeline,
    WrongNumbersPipeline,
    WrongSwapPipeline,
    change_numbers,
    pick_other_answer,
)
from src.common.config import Settings


@pytest.fixture(scope="module")
def questions():
    return load_datasets(["golden", "financebench"])


@pytest.fixture(scope="module")
def answerable(questions):
    return [q for q in questions if not q.is_unanswerable]


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


class LiteralJudge:
    """A fake judge: correct only if the answer is the reference word for word."""

    model = "literal"

    def grade(self, question: str, reference: str, answer: str) -> JudgeVerdict:
        return JudgeVerdict(correct=normalize(answer) == normalize(reference))


# --- changing numbers ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Revenue was $5.2 billion.", "Revenue was $7.1 billion."),  # 5.2 x 1.37 = 7.124
        ("Up 10%.", "Up 14%."),  # 13.7 rounds to 14
        ("Total 1,577 million", "Total 2,160 million"),  # 2160.49, commas kept
        ("From 3.2 to 4.1", "From 4.4 to 5.6"),  # every number changes
        ("Rate 0.01", "Rate 0.04"),  # would round back to itself, so it moves 3 steps
        ("Zero is 0", "Zero is 3"),
        ("No digits here.", "No digits here."),
    ],
)
def test_numbers_are_changed_by_hand_computed_amounts(text: str, expected: str) -> None:
    assert change_numbers(text) == expected


@pytest.mark.parametrize(
    "token", ["1", "9", "10", "99", "0.1", "0.05", "100.00", "12,345", "1,000.5"]
)
def test_every_number_ends_up_different(token: str) -> None:
    assert change_numbers(f"value {token} end") != f"value {token} end"


def test_only_the_digits_change() -> None:
    text = "GOVERN 1.7 raised revenue to $1,577 million (4.1 percent) in FY2022."
    changed = change_numbers(text)
    assert changed != text

    def skeleton(s: str) -> str:
        return re.sub(r"\d[\d,]*\.?\d*", "N", s)  # blank out every number

    assert skeleton(changed) == skeleton(text)  # the words and symbols around them are untouched


# --- choosing another question's answer ---------------------------------------------------


def test_swap_picks_an_answer_from_another_document_in_the_same_dataset(answerable) -> None:
    owners: dict[str, list] = {}
    for q in answerable:
        owners.setdefault(q.expected_answer, []).append(q)
    for q in answerable:
        picked = pick_other_answer(q, answerable)
        assert picked is not None
        assert normalize(picked) != normalize(q.expected_answer)
        assert any(o.document != q.document and o.dataset == q.dataset for o in owners[picked])


def test_swap_is_deterministic(answerable) -> None:
    first = [pick_other_answer(q, answerable) for q in answerable]
    assert first == [pick_other_answer(q, answerable) for q in answerable]


def test_swap_gives_up_when_nothing_suitable_exists(answerable) -> None:
    q = answerable[0]
    same_document_only = [o for o in answerable if o.document == q.document]
    assert pick_other_answer(q, same_document_only) is None


# --- the pipelines ------------------------------------------------------------------------


def test_wrong_numbers_changes_answers_with_numbers_and_abstains_otherwise(
    questions, answerable
) -> None:
    pipeline = WrongNumbersPipeline(questions)
    with_digits = 0
    for q in answerable:
        result = pipeline.answer(q.question)
        assert [c.pages for c in result.chunks] == [[p] for p in q.pages]  # right pages
        if re.search(r"\d", q.expected_answer):
            with_digits += 1
            assert not result.abstained
            assert normalize(result.text) != normalize(q.expected_answer)
        else:
            assert result.abstained and result.text == ABSTAIN_TEXT
    assert with_digits > 100  # the check is not hollow: most answers contain numbers


def test_wrong_swap_answers_every_answerable_question_wrongly(questions, answerable) -> None:
    pipeline = WrongSwapPipeline(questions)
    for q in answerable:
        result = pipeline.answer(q.question)
        assert not result.abstained
        assert normalize(result.text) != normalize(q.expected_answer)
        assert [c.pages for c in result.chunks] == [[p] for p in q.pages]


@pytest.mark.parametrize("cls", [WrongNumbersPipeline, WrongSwapPipeline])
def test_wrong_pipelines_abstain_on_unanswerable_questions(cls, questions) -> None:
    pipeline = cls(questions)
    for q in questions:
        if q.is_unanswerable:
            assert pipeline.answer(q.question).abstained


def test_the_wrong_pipelines_are_available_by_name(questions) -> None:
    assert build_pipeline("wrong-numbers", questions).name == "wrong-numbers"
    assert build_pipeline("wrong-swap", questions).name == "wrong-swap"


# --- end to end with a fake judge ---------------------------------------------------------


def test_a_literal_judge_accepts_the_oracle_and_rejects_both_wrong_pipelines(
    questions, answerable
) -> None:
    judge = LiteralJudge()
    oracle = summarize(evaluate(OraclePipeline(questions), questions, k=5, judge=judge))
    numbers = summarize(evaluate(WrongNumbersPipeline(questions), questions, k=5, judge=judge))
    swap = summarize(evaluate(WrongSwapPipeline(questions), questions, k=5, judge=judge))

    assert oracle["correct_rate_among_judged"] == 1.0 and oracle["n_judge_calls"] == 189
    assert numbers["correct_rate_among_judged"] == 0.0
    assert 100 < numbers["n_judge_calls"] < 189  # answers without numbers are not judged
    assert swap["correct_rate_among_judged"] == 0.0 and swap["n_judge_calls"] == 189
    # Retrieval is perfect for all three, so only the answers differ.
    assert oracle["recall_at_k"] == numbers["recall_at_k"] == swap["recall_at_k"] == 1.0


def test_dry_run_counts_the_calls_a_wrong_pipeline_would_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    fixed = Settings(_env_file=None, openai_api_key=None, judge_model="gpt-6-luna")
    monkeypatch.setattr("eval.run.get_settings", lambda: fixed)
    assert main(["--pipeline", "wrong-swap", "--judge-dry-run", "--out-dir", str(tmp_path)]) == 0
    assert "new paid calls: 189" in capsys.readouterr().out
