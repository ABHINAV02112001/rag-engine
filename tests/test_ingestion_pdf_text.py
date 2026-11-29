from pathlib import Path

import pytest

from src.ingestion.pdf_text import ExtractionError, extract_pdf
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
