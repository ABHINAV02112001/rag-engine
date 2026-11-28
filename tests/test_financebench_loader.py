import json
from pathlib import Path

import pytest

from eval.benchmarks.financebench import (
    build_benchmark,
    build_documents,
    convert_record,
    load_jsonl,
)


def make_record(**overrides) -> dict:
    record = {
        "financebench_id": "financebench_id_00001",
        "question": "What was revenue?",
        "answer": "10 dollars",
        "doc_name": "ACME_2022_10K",
        "company": "Acme",
        "question_type": "metrics-generated",
        "question_reasoning": "Information extraction",
        "evidence": [
            {"doc_name": "ACME_2022_10K", "evidence_page_num": 4, "evidence_text": "x"},
        ],
    }
    record.update(overrides)
    return record


def make_doc_info(name: str = "ACME_2022_10K") -> dict:
    return {
        "doc_name": name,
        "company": "Acme",
        "doc_type": "10K",
        "doc_period": 2022,
        "doc_link": "https://example.com/acme.pdf",
    }


def test_page_numbers_become_one_based() -> None:
    converted = convert_record(make_record())
    assert converted["pages"] == [5]


def test_id_prefix_is_shortened() -> None:
    assert convert_record(make_record())["id"] == "fb-00001"


def test_single_page_is_single_fact() -> None:
    assert convert_record(make_record())["type"] == "single_fact"


def test_several_distinct_pages_are_multi_section() -> None:
    evidence = [
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 9},
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 2},
    ]
    converted = convert_record(make_record(evidence=evidence))
    assert converted["pages"] == [3, 10]
    assert converted["type"] == "multi_section"


def test_same_page_twice_is_deduplicated_and_single_fact() -> None:
    evidence = [
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 7},
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 7},
    ]
    converted = convert_record(make_record(evidence=evidence))
    assert converted["pages"] == [8]
    assert converted["type"] == "single_fact"


def test_source_labels_are_kept_as_extra_fields() -> None:
    converted = convert_record(make_record())
    assert converted["source_question_type"] == "metrics-generated"
    assert converted["source_question_reasoning"] == "Information extraction"


def test_long_evidence_text_is_not_copied() -> None:
    record = make_record(
        evidence=[
            {
                "doc_name": "ACME_2022_10K",
                "evidence_page_num": 0,
                "evidence_text": "SECRET-EVIDENCE",
                "evidence_text_full_page": "SECRET-FULL-PAGE",
            }
        ]
    )
    dumped = json.dumps(convert_record(record))
    assert "SECRET-EVIDENCE" not in dumped
    assert "SECRET-FULL-PAGE" not in dumped


@pytest.mark.parametrize(
    "overrides",
    [
        {"financebench_id": ""},
        {"question": "  "},
        {"answer": ""},
        {"doc_name": ""},
        {"evidence": []},
        {"evidence": [{"doc_name": "ACME_2022_10K", "evidence_page_num": -1}]},
        {"evidence": [{"doc_name": "ACME_2022_10K", "evidence_page_num": "3"}]},
        {"evidence": [{"doc_name": "ACME_2022_10K", "evidence_page_num": True}]},
        {"evidence": [{"doc_name": "OTHER_2020_10K", "evidence_page_num": 1}]},
    ],
)
def test_malformed_records_raise(overrides: dict) -> None:
    with pytest.raises(ValueError):
        convert_record(make_record(**overrides))


def test_build_documents_describes_each_filing() -> None:
    documents = build_documents([make_doc_info()], {"ACME_2022_10K"})
    assert documents["ACME_2022_10K"]["file"] == "data/financebench/pdfs/ACME_2022_10K.pdf"
    assert documents["ACME_2022_10K"]["doc_link"] == "https://example.com/acme.pdf"


def test_build_documents_fails_on_missing_document_info() -> None:
    with pytest.raises(ValueError):
        build_documents([], {"ACME_2022_10K"})


def test_build_benchmark_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError):
        build_benchmark([make_record(), make_record()], [make_doc_info()])


def test_build_benchmark_has_license_and_commit_info() -> None:
    benchmark = build_benchmark([make_record()], [make_doc_info()])
    assert "CC BY-NC" in benchmark["source"]["license"]
    assert len(benchmark["source"]["commit"]) == 40
    assert len(benchmark["questions"]) == 1


def test_load_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert load_jsonl(path) == [{"a": 1}, {"a": 2}]
