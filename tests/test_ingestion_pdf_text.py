from pathlib import Path
from types import SimpleNamespace

import pytest

import src.ingestion.pdf_text as pdf_text
from src.ingestion.pdf_text import ExtractionError, PypdfParser, extract_pdf
from tests.pdf_fixtures import write_encrypted_pdf, write_pdf

PAGES = ["Hello page one", "", "Third page here"]


def test_text_comes_back_page_by_page_with_one_based_numbers(tmp_path: Path) -> None:
    result = extract_pdf(write_pdf(tmp_path / "a.pdf", PAGES))
    assert [p.page for p in result.pages] == [1, 2, 3]
    assert result.pages[0].text.strip() == "Hello page one"
    assert result.pages[2].text.strip() == "Third page here"
    assert result.encrypted is False


def test_a_page_without_text_is_empty_not_missing(tmp_path: Path) -> None:
    result = extract_pdf(write_pdf(tmp_path / "a.pdf", PAGES))
    assert result.pages[1].text.strip() == ""
    assert result.pages[1].error is None


def test_an_encrypted_pdf_with_an_empty_password_opens(tmp_path: Path) -> None:
    path = write_encrypted_pdf(tmp_path / "enc.pdf", PAGES)
    result = extract_pdf(path)
    assert result.encrypted is True
    assert result.pages[0].text.strip() == "Hello page one"
    assert len(result.pages) == 3


def test_a_pdf_that_needs_a_password_raises_without_leaking_text(tmp_path: Path) -> None:
    path = write_encrypted_pdf(tmp_path / "locked.pdf", PAGES, user_password="needed-pw")
    with pytest.raises(ExtractionError) as info:
        extract_pdf(path)
    assert "Hello page one" not in str(info.value)
    assert "needed-pw" not in str(info.value)


def test_a_file_that_is_not_a_pdf_raises(tmp_path: Path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(ExtractionError):
        extract_pdf(path)


def test_a_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError):
        extract_pdf(tmp_path / "nope.pdf")


# --- NUL characters ------------------------------------------------------------------------


class FakeReader:
    """Stands in for pypdf's reader, which is how the failing filings produced NUL text."""

    is_encrypted = False

    def __init__(self, page_texts: list[str]) -> None:
        self.pages = [SimpleNamespace(extract_text=lambda t=t: t) for t in page_texts]


def test_the_parser_returns_the_text_exactly_as_read_nuls_included(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cleaning is not the parser's job any more: it happens after every parser, and is counted."""
    texts = ["FORM 10-K\n\x00 ANNUAL RE", "tated effec\x00ve January", "clean page", ""]
    monkeypatch.setattr(pdf_text, "PdfReader", lambda path: FakeReader(texts))
    result = extract_pdf(tmp_path / "x.pdf")
    assert [p.text for p in result.pages] == texts
    assert [p.page for p in result.pages] == [1, 2, 3, 4]
    assert all(p.error is None for p in result.pages)


# --- the Parser interface ------------------------------------------------------------------


def test_the_pypdf_parser_is_named_with_its_version() -> None:
    name = PypdfParser.name
    assert name.startswith("pypdf ") and name.split(" ")[1][0].isdigit()


def test_the_pypdf_parser_returns_what_extract_pdf_returns(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf", PAGES)
    assert PypdfParser().parse(path) == extract_pdf(path)
