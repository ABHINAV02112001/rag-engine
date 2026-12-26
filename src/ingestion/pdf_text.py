"""Read the text of a PDF, page by page, with pypdf. Plain text only: no layout, no tables.

Page numbers are 1-based positions in the PDF file, the same convention the evaluation sets use.

Hidden text (render mode 3, text under 1 point, text outside the visible page, white text in a
device colour space with nothing but white drawn behind it) is removed page by page by the
ingestion scan (``src.ingestion.scan``). A page with nothing hidden is extracted exactly as
pypdf reads it.

The text comes back exactly as pypdf read it, NUL characters included. Cleaning happens after
every parser, in ``src.ingestion.parsers``, where what it removes is also counted. Words that
lost a ligature, such as "ti" in some American Express filings, stay broken: a known pypdf
limitation.

Never prints or logs page text. Error messages carry only the kind of error.
"""

import importlib.metadata
import logging
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from src.common.types import PageText, ParsedDocument
from src.ingestion.scan import READER_VERSION, scan_pdf_page

# pypdf logs font warnings that can include document details. Keep only real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class ExtractionError(Exception):
    """The PDF could not be opened or read. The message never contains page text."""


def extract_pdf(path: Path) -> ParsedDocument:
    """Return the text of every page, hidden text removed. Raises ExtractionError if the file
    cannot be opened."""
    try:
        reader = PdfReader(str(path))
        encrypted = bool(reader.is_encrypted)
        page_count = len(reader.pages)  # fails here if a password is needed
    except Exception as exc:
        raise ExtractionError(f"cannot open PDF: {type(exc).__name__}") from None

    pages: list[PageText] = []
    hidden: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    unscanned = 0
    for index in range(page_count):
        try:
            text, removed, reasons, unreadable, white_kept = scan_pdf_page(
                reader.pages[index], reader
            )
            pages.append(PageText(page=index + 1, text=text, hidden_characters=removed))
            hidden.update(reasons)
            kept.update(white_kept)
            unscanned += unreadable
        except Exception as exc:
            pages.append(PageText(page=index + 1, text="", error=type(exc).__name__))
    return ParsedDocument(
        pages=pages,
        encrypted=encrypted,
        hidden=dict(hidden),
        unscanned=unscanned,
        kept=dict(kept),
    )


class PypdfParser:
    """The ``Parser`` interface around ``extract_pdf``."""

    name = f"pypdf {importlib.metadata.version('pypdf')} reader {READER_VERSION}"

    def warm_up(self) -> None:
        """Read one tiny page, so the first real document is not timed with first-use costs.
        Kept only for the parse times in eval/bakeoff.md; the app does not call it."""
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
