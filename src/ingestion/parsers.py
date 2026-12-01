"""What happens to every parser's output before chunking, whichever parser produced it.

1. Clean each page (today: drop NUL characters, which Postgres cannot store) and count exactly
   how many characters the cleaning removed. A document where cleaning removed more than
   ``CLEANING_FLAG_SHARE`` of its characters is flagged, not rejected: it is stored, and the
   report names it.
2. Find pages with no text layer (fewer than ``MIN_VISIBLE_CHARACTERS`` visible characters).
   If more than half of the pages have none, the PDF is almost certainly a scan (pictures of
   pages) and is rejected with a clear message. OCR is off, so a scan cannot be read.

What a parser misses compared with a second parser is a different count. It needs two parsers,
so it arrives with the parser bake-off.

Also here: the parsers that need the "bakeoff" dependency group (``uv sync --group bakeoff``).
Their libraries are imported only when a parser runs, so the rest of the project works without
them. PyMuPDF4LLM is licensed AGPL-3.0 (or commercially from Artifex): it is a bake-off
comparison only, and nothing else in the project may import it.

Only counts leave this module. Page text is never printed or logged.
"""

import contextlib
import gc
import importlib.metadata
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.interfaces import Parser
from src.common.text import remove_nul_characters
from src.common.types import PageText, ParsedDocument
from src.ingestion.pdf_text import ExtractionError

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
    characters_parsed: int  # what the parser returned, before cleaning
    characters_removed: int  # what our cleaning removed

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
        cleaned = remove_nul_characters(page.text)
        parsed_total += len(page.text)
        removed_total += len(page.text) - len(cleaned)
        left_out = remove_nul_characters(page.left_out)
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


# --- parsers from the "bakeoff" dependency group ---------------------------------------------

DOCLING_MODELS_DIR = Path.home() / ".cache" / "docling" / "models"
# Docling keeps everything it is converting in memory, so a long document needs a lot of it. It
# converts this many pages at a time, keeps only their text, and frees the rest before the next
# batch. Each batch also converts the page before and the page after it and throws those two
# away: a paragraph that runs across a page break is then joined the same way as in a
# whole-document parse, so the text is the same (``python -m eval.bakeoff batchcheck``). Without
# the extra pages, the text of such a paragraph moved to the page where it is printed, at every
# batch boundary.
DOCLING_BATCH_PAGES = 25


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class DoclingParser:
    """Docling with OCR off: layout, headings and tables as Markdown, one string per page.

    OCR (reading text out of page images) is OFF, always: Docling turns it on by default, and a
    scanned PDF must come out with no text so that the scanned-PDF check can reject it. The
    models are read from a local folder (download them once with
    ``docling.utils.model_downloader.download_models``), so parsing never needs the network.

    The name carries the version and the settings, so the parse cache keeps a separate entry
    for every combination. The batch size is not part of it: it changes how much memory is
    needed, not the text.
    """

    def __init__(
        self,
        models_dir: Path | None = None,
        table_mode: str = "accurate",
        batch_pages: int | None = DOCLING_BATCH_PAGES,
    ) -> None:
        if batch_pages is not None and batch_pages < 1:
            raise ValueError("batch_pages must be at least 1, or None to convert all at once")
        self.models_dir = Path(models_dir) if models_dir else DOCLING_MODELS_DIR
        self.table_mode = table_mode
        self.batch_pages = batch_pages  # None: the whole file in one go
        self._converter: Any = None  # built on first use, never copied between processes

    @property
    def name(self) -> str:
        return f"docling {_version('docling-slim')} ocr=off tables={self.table_mode}"

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_converter": None}

    def pipeline_options(self) -> Any:
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

        options = PdfPipelineOptions(do_ocr=False, artifacts_path=self.models_dir)
        options.table_structure_options.mode = TableFormerMode(self.table_mode)
        return options

    def warm_up(self) -> None:
        """Load the models now, so the first document's parse time does not include loading."""
        from docling.datamodel.base_models import InputFormat

        self._get_converter().initialize_pipeline(InputFormat.PDF)

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.document_converter import DocumentConverter, PdfFormatOption

            # Docling's warnings describe table cells. Keep only real errors, as with pypdf.
            for logger in ("docling", "docling_ibm_models", "docling_core"):
                logging.getLogger(logger).setLevel(logging.ERROR)
            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=self.pipeline_options())
                }
            )
        return self._converter

    def parse(self, path: Path) -> ParsedDocument:
        converter = self._get_converter()
        pages: list[PageText] = []
        start = 1
        total: int | None = None
        while total is None or start <= total:
            end = None if self.batch_pages is None else start + self.batch_pages - 1
            try:
                if end is None:
                    result = converter.convert(path)
                else:
                    # Page numbers inside a range stay absolute: page 30 is page 30. One extra
                    # page on each side is converted, and not kept (see DOCLING_BATCH_PAGES).
                    result = converter.convert(path, page_range=(max(1, start - 1), end + 1))
            except Exception as exc:
                raise ExtractionError(
                    f"Docling could not read the file: {type(exc).__name__}"
                ) from None
            document = result.document
            total = max(getattr(result.input, "page_count", 0), max(document.pages, default=0))
            last = total if end is None else min(end, total)
            pages.extend(self._export_pages(document, start, last))
            del result, document  # keep only the text, so the batch's memory can be freed
            gc.collect()
            start = last + 1
        return ParsedDocument(pages=pages)

    @staticmethod
    def _export_pages(document: Any, first: int, last: int) -> list[PageText]:
        from docling_core.types.doc.document import ContentLayer

        pages = []
        for number in range(first, last + 1):
            if number in document.pages:
                # image_placeholder="" keeps Docling's "<!-- image -->" markers out of the text
                text = document.export_to_markdown(page_no=number, image_placeholder="")
                # Page headers and footers sit in Docling's "furniture" layer, which the export
                # above leaves out. Keep them apart, so they are not counted as lost text.
                left_out = document.export_to_markdown(
                    page_no=number,
                    image_placeholder="",
                    included_content_layers={ContentLayer.FURNITURE},
                )
                pages.append(PageText(page=number, text=text, left_out=left_out))
            else:
                pages.append(PageText(page=number, text="", error="missing from Docling output"))
        return pages


class PyMuPDF4LLMParser:
    """PyMuPDF4LLM (AGPL-3.0, bake-off only): Markdown with tables, one string per page.

    Version 0.2.4 with pymupdf 1.26.7 is used because newer versions need ``pymupdf-layout``,
    whose licence could not be verified.
    """

    @property
    def name(self) -> str:
        return f"pymupdf4llm {_version('pymupdf4llm')} (pymupdf {_version('pymupdf')})"

    def warm_up(self) -> None:
        """Load both libraries and convert one tiny page, so loading is not timed."""
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import pymupdf
            import pymupdf4llm

            document = pymupdf.open()
            try:
                document.new_page().insert_text((72, 72), "warm up")
                pymupdf4llm.to_markdown(document, page_chunks=True, show_progress=False)
            finally:
                document.close()

    def parse(self, path: Path) -> ParsedDocument:
        # The library prints an advertisement for another package when it loads. Drop all output.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import pymupdf
            import pymupdf4llm

            try:
                document = pymupdf.open(str(path))
            except Exception as exc:
                raise ExtractionError(f"cannot open PDF: {type(exc).__name__}") from None
            try:
                if document.needs_pass:
                    raise ExtractionError("cannot open PDF: a password is needed")
                # is_encrypted turns False once the empty password has opened the file,
                # so ask the file's own metadata instead
                encrypted = bool((document.metadata or {}).get("encryption"))
                count = document.page_count
                chunks = pymupdf4llm.to_markdown(document, page_chunks=True, show_progress=False)
            except ExtractionError:
                raise
            except Exception as exc:
                raise ExtractionError(
                    f"pymupdf4llm could not read the file: {type(exc).__name__}"
                ) from None
            finally:
                document.close()
        by_page = {int(c["metadata"]["page"]): str(c["text"]) for c in chunks}
        pages = [PageText(page=n, text=by_page.get(n, "")) for n in range(1, count + 1)]
        return ParsedDocument(pages=pages, encrypted=encrypted)
