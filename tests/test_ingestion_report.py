import json
from pathlib import Path

import pytest

import src.ingestion.corpus as corpus_module
from src.ingestion.chunking import TiktokenEncoder
from src.ingestion.corpus import DATA_DIR, CorpusDocument, load_corpus
from src.ingestion.report import (
    DocStats,
    analyze,
    print_report,
    run,
    totals,
)
from tests.pdf_fixtures import write_encrypted_pdf, write_pdf
from tests.test_ingestion_chunking import WordEncoder, words


def doc(path: Path, name: str = "doc", workspace: str = "eval-golden") -> CorpusDocument:
    return CorpusDocument(workspace=workspace, document=name, path=path)


# --- the list of documents ----------------------------------------------------------------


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
    from eval.datasets import load_dataset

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


# --- counting one document ----------------------------------------------------------------


def test_a_document_is_counted_page_by_page(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf", [words(0, 3), "", words(3, 4)])
    stats = analyze(doc(path), WordEncoder())
    assert stats.opened and not stats.encrypted and stats.error is None
    assert stats.pages == 3
    assert stats.empty_pages == [2]
    assert stats.text_tokens == 7
    assert stats.chunks == 1
    assert stats.chunk_tokens == 7


def test_short_pages_are_counted_as_sparse_but_empty_ones_are_not(tmp_path: Path) -> None:
    long_page = " ".join(f"word{i}" for i in range(30))  # well over 50 characters
    path = write_pdf(tmp_path / "a.pdf", ["Hi", "", long_page])
    stats = analyze(doc(path), WordEncoder())
    assert stats.sparse_pages == 1
    assert stats.empty_pages == [2]


def test_an_encrypted_document_that_opens_is_marked_as_encrypted(tmp_path: Path) -> None:
    path = write_encrypted_pdf(tmp_path / "e.pdf", [words(0, 5)])
    stats = analyze(doc(path), WordEncoder())
    assert stats.encrypted and stats.opened
    assert stats.pages == 1 and stats.text_tokens == 5


def test_a_document_that_cannot_be_opened_is_reported_not_fatal(tmp_path: Path) -> None:
    locked = write_encrypted_pdf(tmp_path / "l.pdf", [words(0, 5)], user_password="pw")
    stats = analyze(doc(locked), WordEncoder())
    assert not stats.opened and stats.error.startswith("cannot open PDF")
    assert analyze(doc(tmp_path / "missing.pdf"), WordEncoder()).error == "file not found"


def test_long_documents_are_split_into_overlapping_chunks(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "long.pdf", [words(0, 2000)])
    stats = analyze(doc(path), WordEncoder())
    assert stats.chunks == 3
    assert stats.chunk_tokens == 800 + 800 + 600  # overlap is embedded twice, so more than 2000
    assert stats.text_tokens == 2000


# --- totals and the exact cost --------------------------------------------------------------


def test_totals_add_up_and_price_the_embedded_tokens_exactly() -> None:
    a = DocStats("w", "a", opened=True, pages=10, empty_pages=[3], chunks=4, chunk_tokens=2_000_000)
    b = DocStats("w", "b", opened=True, pages=5, chunks=2, chunk_tokens=123_456)
    t = totals([a, b])
    assert (t["documents"], t["pages"], t["empty_pages"], t["chunks"]) == (2, 15, 1, 6)
    assert t["chunk_tokens"] == 2_123_456
    assert t["embedding_cost_usd"] == 0.042469  # 2,123,456 tokens x $0.02 per million, to 6 places
    assert totals([DocStats("w", "x", chunk_tokens=1_000_000)])["embedding_cost_usd"] == 0.02


# --- running over many documents ------------------------------------------------------------


def test_run_reports_progress_and_keeps_every_result(tmp_path: Path) -> None:
    docs = [doc(write_pdf(tmp_path / f"{i}.pdf", [words(0, 10)]), name=f"d{i}") for i in range(3)]
    seen = []
    results = run(docs, encoder=WordEncoder(), progress=lambda i, n, s: seen.append((i, n)))
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert [s.document for s in results] == ["d0", "d1", "d2"]


def test_run_works_across_several_processes(tmp_path: Path) -> None:
    try:
        TiktokenEncoder()
    except Exception:
        pytest.skip("tokenizer data could not be loaded")
    docs = [
        doc(write_pdf(tmp_path / f"{i}.pdf", ["Some ordinary words on a page."]), name=f"d{i}")
        for i in range(2)
    ]
    results = run(docs, workers=2)
    assert [s.document for s in results] == ["d0", "d1"]
    assert all(s.opened and s.pages == 1 and s.chunks == 1 for s in results)


# --- what gets printed ---------------------------------------------------------------------


def test_the_report_shows_counts_and_names_but_never_page_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "SECRETPAGETEXT"
    good = write_pdf(tmp_path / "good.pdf", [f"{secret} one two three", ""])
    locked = write_encrypted_pdf(tmp_path / "locked.pdf", [secret], user_password="pw")
    enc = write_encrypted_pdf(tmp_path / "enc.pdf", [f"{secret} four five"])
    stats = run([doc(good, "good"), doc(locked, "locked"), doc(enc, "enc")], encoder=WordEncoder())
    print_report(stats, "fake-encoding", seconds=1.0)
    out = capsys.readouterr().out

    assert secret not in out
    assert "documents that could not be opened: 1" in out and "eval-golden/locked" in out
    assert "encrypted documents: 1" in out and "eval-golden/enc: opened" in out
    assert "documents with pages that have no extractable text: 1" in out
    assert "eval-golden/good: 1 of 2 pages: 2" in out
    assert "TOTAL" in out and "$" in out
