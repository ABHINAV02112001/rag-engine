"""Read the text of a PDF, page by page, with pypdf. Plain text only: no layout, no tables.

This is the deliberately naive Phase 1 parser. Page numbers are 1-based positions in the PDF
file, the same convention the evaluation sets use.

The text comes back exactly as pypdf read it, NUL characters included. Cleaning happens after
every parser, in ``src.ingestion.parsers``, where what it removes is also counted. Words that
lost a ligature, such as "ti" in some American Express filings, stay broken: a known pypdf
limitation to revisit with the Phase 2 parser.

Never prints or logs page text. Error messages carry only the kind of error.
"""

import importlib.metadata
import logging
from pathlib import Path

from pypdf import PdfReader

from src.common.types import PageText, ParsedDocument

# pypdf logs font warnings that can include document details. Keep only real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class ExtractionError(Exception):
    """The PDF could not be opened or read. The message never contains page text."""


def extract_pdf(path: Path) -> ParsedDocument:
    """Return the raw text of every page. Raises ExtractionError if the file cannot be opened."""
    try:
        reader = PdfReader(str(path))
        encrypted = bool(reader.is_encrypted)
        page_count = len(reader.pages)  # fails here if a password is needed
    except Exception as exc:
        raise ExtractionError(f"cannot open PDF: {type(exc).__name__}") from None

    pages: list[PageText] = []
    for index in range(page_count):
        try:
            text = reader.pages[index].extract_text() or ""
            pages.append(PageText(page=index + 1, text=text))
        except Exception as exc:
            pages.append(PageText(page=index + 1, text="", error=type(exc).__name__))
    return ParsedDocument(pages=pages, encrypted=encrypted)


class PypdfParser:
    """The ``Parser`` interface around ``extract_pdf``."""

    name = f"pypdf {importlib.metadata.version('pypdf')}"

    def warm_up(self) -> None:
        """Read one tiny page, so the first real document is not timed with first-use costs."""
        import io

        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(72, 72)
        buffer = io.BytesIO()
        writer.write(buffer)
        buffer.seek(0)
        PdfReader(buffer).pages[0].extract_text()

    def parse(self, path: Path) -> ParsedDocument:
        return extract_pdf(path)
