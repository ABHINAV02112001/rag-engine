"""Convert the FinanceBench open-source sample into our golden-set format.

Source data (CC BY-NC 4.0, non-commercial use): https://github.com/patronus-ai/financebench
The raw files live in data/financebench/ (git-ignored). Run:

    uv run python -m eval.benchmarks.financebench

Page numbers: FinanceBench stores ``evidence_page_num`` as a zero-indexed PDF page.
We convert to our convention: ``pages`` is the 1-based position of the page in the PDF.
Printed page labels are not included for this benchmark.

This module prints only counts. It never prints question or document text.
"""

import argparse
import json
from pathlib import Path
from typing import Any

PINNED_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
ID_PREFIX = "financebench_id_"
TYPES = ["single_fact", "table_lookup", "multi_section", "definition", "unanswerable"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file into a list of dicts, skipping blank lines."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def convert_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one FinanceBench question record. Raises ValueError if it is malformed."""
    raw_id = str(record.get("financebench_id", "")).strip()
    if not raw_id:
        raise ValueError("record has no financebench_id")
    qid = f"fb-{raw_id.removeprefix(ID_PREFIX)}"

    question = str(record.get("question", "")).strip()
    answer = str(record.get("answer", "")).strip()
    doc_name = str(record.get("doc_name", "")).strip()
    if not question or not answer or not doc_name:
        raise ValueError(f"{qid}: question, answer and doc_name must all be non-empty")

    evidence = record.get("evidence") or []
    if not evidence:
        raise ValueError(f"{qid}: no evidence")

    pages: set[int] = set()
    for item in evidence:
        if item.get("doc_name") != doc_name:
            raise ValueError(f"{qid}: evidence comes from a different document")
        page = item.get("evidence_page_num")
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            raise ValueError(f"{qid}: bad evidence_page_num {page!r}")
        pages.add(page + 1)  # zero-indexed -> 1-based

    sorted_pages = sorted(pages)
    return {
        "id": qid,
        "document": doc_name,
        "question": question,
        "expected_answer": answer,
        "pages": sorted_pages,
        "type": "multi_section" if len(sorted_pages) > 1 else "single_fact",
        "source_question_type": record.get("question_type"),
        "source_question_reasoning": record.get("question_reasoning"),
    }


def build_documents(doc_info: list[dict[str, Any]], needed: set[str]) -> dict[str, dict[str, Any]]:
    """Describe each filing that the questions use."""
    by_name = {d["doc_name"]: d for d in doc_info}
    documents: dict[str, dict[str, Any]] = {}
    for name in sorted(needed):
        info = by_name.get(name)
        if info is None:
            raise ValueError(f"no document information for {name}")
        documents[name] = {
            "title": f"{info.get('company')} {info.get('doc_type')} {info.get('doc_period')}",
            "file": f"data/financebench/pdfs/{name}.pdf",
            "kind": "company filing",
            "doc_link": info.get("doc_link"),
        }
    return documents


def build_benchmark(
    records: list[dict[str, Any]], doc_info: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build the full converted benchmark file."""
    questions = [convert_record(r) for r in records]
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    needed = {q["document"] for q in questions}
    return {
        "name": "financebench_open_v0",
        "version": "0.1",
        "description": (
            "FinanceBench open-source sample (150 questions about public company filings), "
            "converted to the golden-set format. Contains no unanswerable questions."
        ),
        "page_convention": (
            "pages = 1-based position of the page inside the PDF file "
            "(FinanceBench stores these zero-indexed; we add 1). No page labels for this file."
        ),
        "source": {
            "dataset": "FinanceBench open-source sample",
            "repository": "https://github.com/patronus-ai/financebench",
            "commit": PINNED_COMMIT,
            "license": "CC BY-NC 4.0 (non-commercial use only)",
            "paper": "https://arxiv.org/abs/2311.11944",
            "changes": (
                "Converted to the golden-set format: page numbers shifted to 1-based, "
                "ids renamed, type tag assigned by rule, long evidence text removed."
            ),
        },
        "types": TYPES,
        "documents": build_documents(doc_info, needed),
        "questions": questions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/financebench"))
    parser.add_argument("--out", type=Path, default=Path("eval/financebench_open_v0.json"))
    args = parser.parse_args()

    records = load_jsonl(args.data_dir / "financebench_open_source.jsonl")
    doc_info = load_jsonl(args.data_dir / "financebench_document_information.jsonl")
    benchmark = build_benchmark(records, doc_info)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(benchmark, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    counts: dict[str, int] = {}
    for q in benchmark["questions"]:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
    print(
        f"wrote {len(benchmark['questions'])} questions over {len(benchmark['documents'])} filings"
    )
    print(f"types: {counts}")


if __name__ == "__main__":
    main()
