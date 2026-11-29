"""Read the text of a PDF, page by page, with pypdf. Plain text only: no layout, no tables.

This is the deliberately naive Phase 1 parser. Page numbers are 1-based positions in the PDF
file, the same convention the evaluation sets use.

NUL characters are removed from the text (see ``remove_nul_characters``): the database cannot
store them. Words that lost a ligature this way, such as "ti" in some American Express filings,
stay broken: a known pypdf limitation to revisit with the Phase 2 parser.

Never prints or logs page text. Error messages carry only the kind of error.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.common.text import remove_nul_characters

# pypdf logs font warnings that can include document details. Keep only real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class ExtractionError(Exception):
    """The PDF could not be opened or read. The message never contains page text."""


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based position in the PDF
    text: str
    error: str | None = None  # type of the error if this page could not be read


@dataclass(frozen=True)
class ExtractedPdf:
    pages: list[PageText]
    encrypted: bool  # True if the file was encrypted (opened with the empty password)


def extract_pdf(path: Path) -> ExtractedPdf:
    """Return the text of every page. Raises ExtractionError if the file cannot be opened."""
    try:
        reader = PdfReader(str(path))
        encrypted = bool(reader.is_encrypted)
        page_count = len(reader.pages)  # fails here if a password is needed
    except Exception as exc:
        raise ExtractionError(f"cannot open PDF: {type(exc).__name__}") from None

    pages: list[PageText] = []
    for index in range(page_count):
        try:
            text = remove_nul_characters(reader.pages[index].extract_text() or "")
            pages.append(PageText(page=index + 1, text=text))
        except Exception as exc:
            pages.append(PageText(page=index + 1, text="", error=type(exc).__name__))
    return ExtractedPdf(pages=pages, encrypted=encrypted)
