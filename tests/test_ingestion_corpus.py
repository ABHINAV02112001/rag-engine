import json
from pathlib import Path

import pytest

import src.ingestion.corpus as corpus_module
from eval.datasets import load_dataset
from src.ingestion.corpus import DATA_DIR, load_corpus


def test_the_golden_workspace_has_the_three_documents() -> None:
    docs = load_corpus(["eval-golden"])
    assert {d.document for d in docs} == {
        "fed-mpr-2026-07",
        "lost-in-the-middle",
        "nist-ai-rmf-1-0",
    }


def test_the_financebench_workspace_has_84_filings() -> None:
    assert len(load_corpus(["eval-financebench"])) == 84


def test_every_document_is_inside_the_data_folder_and_ids_are_unique() -> None:
    docs = load_corpus()
    assert len(docs) == 87
    assert all(DATA_DIR.resolve() in d.path.parents for d in docs)
    assert len({(d.workspace, d.document) for d in docs}) == 87


def test_document_ids_match_the_ids_the_questions_use() -> None:
    for workspace, dataset in [("eval-golden", "golden"), ("eval-financebench", "financebench")]:
        wanted = {q.document for q in load_dataset(dataset)}
        assert {d.document for d in load_corpus([workspace])} == wanted


def test_an_unknown_workspace_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_corpus(["nope"])


def test_a_file_outside_data_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"documents": {"x": {"file": "../elsewhere/x.pdf"}}}))
    monkeypatch.setitem(corpus_module.CORPORA, "eval-golden", manifest)
    with pytest.raises(ValueError, match="inside data"):
        load_corpus(["eval-golden"])
