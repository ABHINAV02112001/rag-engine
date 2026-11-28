import pytest

from eval.datasets import load_dataset, load_datasets, parse_questions


def raw_question(**overrides) -> dict:
    item = {
        "id": "q-1",
        "document": "doc-a",
        "question": "What is it?",
        "expected_answer": "It is a thing.",
        "pages": [3],
        "type": "single_fact",
    }
    item.update(overrides)
    return item


def test_golden_set_loads_with_expected_shape() -> None:
    questions = load_dataset("golden")
    assert len(questions) == 47
    assert sum(q.is_unanswerable for q in questions) == 8


def test_financebench_loads_with_expected_shape() -> None:
    questions = load_dataset("financebench")
    assert len(questions) == 150
    assert not any(q.is_unanswerable for q in questions)


def test_all_datasets_have_unique_ids() -> None:
    assert len(load_datasets(["golden", "financebench"])) == 197


def test_unknown_dataset_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_dataset("nope")


def test_valid_question_parses() -> None:
    questions = parse_questions({"questions": [raw_question()]}, "golden")
    assert questions[0].dataset == "golden"
    assert questions[0].pages == [3]


@pytest.mark.parametrize(
    "overrides",
    [
        {"type": "mystery"},
        {"pages": [0]},
        {"pages": []},
        {"expected_answer": None},
        {"expected_answer": ""},
        {"question": ""},
        {"type": "unanswerable"},  # still has an answer and pages
    ],
)
def test_inconsistent_questions_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError):
        parse_questions({"questions": [raw_question(**overrides)]}, "golden")


def test_unanswerable_needs_no_answer_and_no_pages() -> None:
    item = raw_question(type="unanswerable", expected_answer=None, pages=[])
    questions = parse_questions({"questions": [item]}, "golden")
    assert questions[0].is_unanswerable


def test_error_message_does_not_contain_question_text() -> None:
    secret = "SECRET QUESTION TEXT"
    with pytest.raises(ValueError) as info:
        parse_questions({"questions": [raw_question(question=secret, type="mystery")]}, "golden")
    assert secret not in str(info.value)


def test_missing_field_is_reported_by_name_without_question_text() -> None:
    secret = "SECRET QUESTION TEXT"
    item = raw_question(question=secret)
    del item["pages"]
    with pytest.raises(ValueError) as info:
        parse_questions({"questions": [item]}, "golden")
    assert "q-1" in str(info.value)
    assert "pages" in str(info.value)
    assert secret not in str(info.value)
