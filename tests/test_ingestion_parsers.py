from pathlib import Path

import pytest

from src.common.types import PageText, ParsedDocument
from src.ingestion.parsers import (
    CLEANING_FLAG_SHARE,
    MIN_VISIBLE_CHARACTERS,
    ScannedPdfError,
    TextReport,
    has_no_text,
    read_document,
)
from src.ingestion.pdf_text import PypdfParser
from tests.pdf_fixtures import write_pdf

TEXT = "A page with plenty of ordinary visible text on it."  # well over 20 visible characters


class FakeParser:
    """Any object with a name and a parse() is a parser. Returns the given pages."""

    name = "fake 1.0"

    def __init__(self, page_texts: list[str], errors: dict[int, str] | None = None) -> None:
        errors = errors or {}
        self.result = ParsedDocument(
            pages=[
                PageText(page=i + 1, text=t, error=errors.get(i + 1))
                for i, t in enumerate(page_texts)
            ]
        )

    def parse(self, path: Path) -> ParsedDocument:
        return self.result


def read(page_texts: list[str], **kwargs):
    return read_document(FakeParser(page_texts, **kwargs), Path("unused.pdf"))


# --- cleaning, and counting exactly what it removed ----------------------------------------


def test_cleaning_removes_nuls_and_counts_every_removed_character() -> None:
    texts = [TEXT + "effec\x00ve", TEXT + "\x00\x00", TEXT]
    result = read(texts)
    assert [p.text for p in result.pages] == [TEXT + "effecve", TEXT, TEXT]
    assert result.report.characters_removed == 3
    assert result.report.characters_parsed == sum(len(t) for t in texts)


def test_clean_text_counts_zero_and_comes_back_unchanged() -> None:
    result = read([TEXT, TEXT])
    assert [p.text for p in result.pages] == [TEXT, TEXT]
    assert result.report.characters_removed == 0 and not result.report.flagged


def test_page_numbers_and_page_errors_survive_cleaning() -> None:
    result = read([TEXT + "\x00", "", TEXT], errors={2: "KeyError"})
    assert [p.page for p in result.pages] == [1, 2, 3]
    assert [p.error for p in result.pages] == [None, "KeyError", None]


def test_the_report_counts_pages_and_pages_without_text() -> None:
    report = read([TEXT, "", TEXT, "   \n "]).report
    assert (report.page_count, report.pages_without_text) == (4, 2)


# --- the flag -------------------------------------------------------------------------------


def report(parsed: int, removed: int) -> TextReport:
    return TextReport(
        page_count=1, pages_without_text=0, characters_parsed=parsed, characters_removed=removed
    )


def test_the_flag_is_raised_only_above_one_in_ten_thousand() -> None:
    assert CLEANING_FLAG_SHARE == 0.0001
    assert not report(1_000_000, 100).flagged  # exactly at the limit
    assert report(1_000_000, 101).flagged
    # The real case behind the flag: 589 NULs in 821,538 characters (AmEx 2022).
    assert report(821_538, 589).flagged


def test_a_document_with_no_characters_is_not_flagged() -> None:
    assert report(0, 0).removed_share == 0.0 and not report(0, 0).flagged


def test_the_description_has_counts_and_a_percentage() -> None:
    assert report(821_538, 589).describe() == (
        "cleaning removed 589 of 821,538 characters (0.072%)"
    )


# --- pages with no text layer, and scanned PDFs ---------------------------------------------


def test_a_page_needs_20_visible_characters_to_count_as_text() -> None:
    assert MIN_VISIBLE_CHARACTERS == 20
    assert has_no_text("x" * 19)
    assert not has_no_text("x" * 20)
    assert has_no_text(" \n\t" * 50 + "x" * 19)  # whitespace is not visible text


def test_a_page_of_only_nuls_has_no_text_after_cleaning() -> None:
    assert read([TEXT, "\x00" * 40]).report.pages_without_text == 1


def test_a_pdf_where_most_pages_have_no_text_is_rejected_as_scanned() -> None:
    with pytest.raises(ScannedPdfError) as info:
        read([TEXT, "", "", ""])
    message = str(info.value)
    assert message.startswith("looks scanned: 3 of 4 pages have no text layer.")
    assert "Scanned PDFs are not supported" in message and "OCR" in message
    assert TEXT not in message  # counts only, never page text


def test_exactly_half_the_pages_without_text_is_not_rejected() -> None:
    assert read([TEXT, ""]).report.pages_without_text == 1


def test_a_pdf_with_some_image_pages_is_kept() -> None:
    # Like WALMART_2019_10K: 29 of 155 pages without text, the highest share in the eval set.
    report_ = read([TEXT] * 126 + [""] * 29).report
    assert (report_.page_count, report_.pages_without_text) == (155, 29)


def test_a_file_with_no_pages_is_not_called_scanned() -> None:
    report_ = read([]).report
    assert (report_.page_count, report_.pages_without_text, report_.characters_parsed) == (0, 0, 0)


# --- with the real pypdf parser and real PDF files ------------------------------------------


def test_a_real_text_pdf_is_read_and_counted(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf", [TEXT, TEXT])
    result = read_document(PypdfParser(), path)
    assert [p.text.strip() for p in result.pages] == [TEXT, TEXT]
    assert result.report.page_count == 2 and result.report.pages_without_text == 0
    assert result.report.characters_removed == 0


def test_a_real_pdf_of_blank_pages_is_rejected_as_scanned(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "blank.pdf", ["", "", TEXT])
    with pytest.raises(ScannedPdfError, match="2 of 3 pages"):
        read_document(PypdfParser(), path)
