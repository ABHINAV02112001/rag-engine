"""Load and validate the evaluation question sets."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator

EVAL_DIR = Path(__file__).parent
DATASET_FILES = {
    "golden": EVAL_DIR / "golden_set_v0.json",
    "financebench": EVAL_DIR / "financebench_open_v0.json",
}
QUESTION_TYPES = {"single_fact", "table_lookup", "multi_section", "definition", "unanswerable"}


class EvalQuestion(BaseModel):
    """One question with its expected answer and evidence pages."""

    id: str = Field(min_length=1)
    dataset: str
    document: str = Field(min_length=1)
    question: str = Field(min_length=1)
    # None means the document does not answer the question (the system should abstain).
    expected_answer: str | None
    # 1-based PDF page positions where the answer is found. Empty when unanswerable.
    pages: list[int]
    type: str

    @model_validator(mode="after")
    def check_consistency(self) -> "EvalQuestion":
        if self.type not in QUESTION_TYPES:
            raise ValueError(f"{self.id}: unknown type {self.type!r}")
        if any(p < 1 for p in self.pages):
            raise ValueError(f"{self.id}: pages must be 1-based")
        if self.is_unanswerable:
            if self.expected_answer is not None or self.pages:
                raise ValueError(f"{self.id}: unanswerable needs no answer and no pages")
        elif not self.expected_answer or not self.pages:
            raise ValueError(f"{self.id}: answerable needs an answer and pages")
        return self

    @property
    def is_unanswerable(self) -> bool:
        return self.type == "unanswerable"


def parse_questions(raw: dict[str, Any], dataset: str) -> list[EvalQuestion]:
    """Turn the JSON content of a question file into validated questions."""
    questions = []
    for item in raw["questions"]:
        try:
            questions.append(
                EvalQuestion(
                    id=item["id"],
                    dataset=dataset,
                    document=item["document"],
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    pages=item["pages"],
                    type=item["type"],
                )
            )
        except KeyError as exc:
            raise ValueError(
                f"bad question {item.get('id', '?')} in {dataset}: missing field {exc}"
            ) from None
        except ValidationError as exc:
            # Report the question id and the problem messages, never the question text.
            problems = "; ".join(e["msg"] for e in exc.errors(include_input=False))
            raise ValueError(
                f"bad question {item.get('id', '?')} in {dataset}: {problems}"
            ) from None
    return questions


def load_dataset(name: str) -> list[EvalQuestion]:
    """Load one named dataset ('golden' or 'financebench')."""
    if name not in DATASET_FILES:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASET_FILES)}")
    raw = json.loads(DATASET_FILES[name].read_text(encoding="utf-8"))
    questions = parse_questions(raw, name)
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {name}")
    return questions


def load_datasets(names: list[str]) -> list[EvalQuestion]:
    """Load several datasets and check ids are unique across all of them."""
    questions: list[EvalQuestion] = []
    for name in names:
        questions.extend(load_dataset(name))
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids across datasets")
    return questions
