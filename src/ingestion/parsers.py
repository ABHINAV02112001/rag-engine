"""What happens to every parser's output before chunking, whichever parser produced it.

1. Clean each page (drop NUL characters, which Postgres cannot store, and zero-width and
   text-direction characters, which the ingestion scan strips) and count exactly how many
   characters were removed, adding the hidden text the reader itself removed. A document
   where cleaning removed more than ``CLEANING_FLAG_SHARE`` of its characters is flagged, not
   rejected: it is stored, and the report names it.
2. Find pages with no text layer (fewer than ``MIN_VISIBLE_CHARACTERS`` visible characters).
   If more than half of the pages have none, the PDF is almost certainly a scan (pictures of
   pages) and is rejected with a clear message. OCR is off, so a scan cannot be read.

What a parser misses compared with a second parser is a different count. It needs two parsers,
so it arrives with the parser bake-off.

Only counts leave this module. Page text is never printed or logged.
"""

from dataclasses import dataclass
from pathlib import Path

from src.common.interfaces import Parser
from src.common.text import remove_nul_characters
from src.common.types import PageText
from src.ingestion.scan import strip_invisible

# A page with fewer visible (non-space) characters than this has no usable text layer.
# Measured on the 87 eval PDFs (12,155 pages): all but 4 of the pages below 20 are also below 5,
# so these are blank or image-only pages, not short ones. A page reading only "This page
# intentionally left blank" has 30 visible characters and counts as text.
MIN_VISIBLE_CHARACTERS = 20

# A PDF is rejected as scanned when MORE than this share of its pages has no text layer.
# The highest share among the 87 eval PDFs is 0.187 (29 of 155 pages), far below.
SCANNED_SHARE = 0.5

# Flag a document when cleaning removed more than this share of its characters (1 in 10,000).
# Among the 87 eval PDFs only AMERICANEXPRESS_2022_10K is above (589 NULs, 0.072%, each one a
# lost ligature such as the "ti" in "effective"). The next highest is 0.008%.
CLEANING_FLAG_SHARE = 0.0001


class ScannedPdfError(Exception):
    """Most pages have no text layer. The message carries counts only."""


@dataclass(frozen=True)
class TextReport:
    """Counts for one document. No text."""

    page_count: int
    pages_without_text: int
    characters_parsed: int  # what the parser read, before cleaning (hidden text included)
    characters_removed: int  # what our cleaning and the scan removed (hidden text included)

    @property
    def removed_share(self) -> float:
        return self.characters_removed / self.characters_parsed if self.characters_parsed else 0.0

    @property
    def flagged(self) -> bool:
        return self.removed_share > CLEANING_FLAG_SHARE

    def describe(self) -> str:
        """One line for the console, e.g. 'cleaning removed 589 of 821,538 characters (0.072%)'."""
        return (
            f"cleaning removed {self.characters_removed:,} of {self.characters_parsed:,} "
            f"characters ({100 * self.removed_share:.3f}%)"
        )


@dataclass(frozen=True)
class ReadDocument:
    pages: list[PageText]  # cleaned
    report: TextReport


def visible_characters(text: str) -> int:
    return sum(not c.isspace() for c in text)


def has_no_text(text: str) -> bool:
    return visible_characters(text) < MIN_VISIBLE_CHARACTERS


def scanned_message(pages_without_text: int, page_count: int) -> str:
    return (
        f"looks scanned: {pages_without_text} of {page_count} pages have no text layer. "
        "Scanned PDFs are not supported: use a PDF with selectable text, or run OCR on it first"
    )


def read_document(parser: Parser, path: Path) -> ReadDocument:
    """Parse, clean and check one file. Raises ScannedPdfError, or the parser's own errors.

    The scanned-PDF check only applies to parsers of paged formats. A reader that sets
    ``paginated = False`` (Markdown, HTML, DOCX, plain text: see formats.py) returns one page for
    the whole file, and a short note must not be mistaken for a scan.
    """
    parsed = parser.parse(path)
    pages: list[PageText] = []
    parsed_total = removed_total = 0
    for page in parsed.pages:
        cleaned = strip_invisible(remove_nul_characters(page.text))
        parsed_total += len(page.text) + page.hidden_characters
        removed_total += len(page.text) - len(cleaned) + page.hidden_characters
        left_out = strip_invisible(remove_nul_characters(page.left_out))
        pages.append(PageText(page=page.page, text=cleaned, error=page.error, left_out=left_out))

    paginated = getattr(parser, "paginated", True)
    without_text = sum(has_no_text(p.text) for p in pages) if paginated else 0
    if paginated and pages and without_text / len(pages) > SCANNED_SHARE:
        raise ScannedPdfError(scanned_message(without_text, len(pages)))
    report = TextReport(
        page_count=len(pages),
        pages_without_text=without_text,
        characters_parsed=parsed_total,
        characters_removed=removed_total,
    )
    return ReadDocument(pages=pages, report=report)
