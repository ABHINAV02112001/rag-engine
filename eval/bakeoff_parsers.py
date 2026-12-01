"""The two parsers that exist only for the parser bake-off: Docling and PyMuPDF4LLM.

They need the optional "bakeoff" dependency group (``uv sync --group bakeoff``); their libraries
are imported only when a parser runs, so importing this module needs nothing extra. They live
here, next to the bake-off code that uses them (``eval/bakeoff.py``), and not in the runtime
package: PyMuPDF4LLM is licensed AGPL-3.0 (or commercially from Artifex). Nothing under ``src/``
may import it, and a test checks that the runtime entry points load none of these libraries.

Both follow the ``Parser`` interface of ``src/common/interfaces.py`` and return the text exactly
as the library read it, like ``PypdfParser``: cleaning and the scanned-PDF check happen afterwards,
in ``src.ingestion.parsers.read_document``, the same for every parser.
"""

import contextlib
import gc
import importlib.metadata
import io
import logging
from pathlib import Path
from typing import Any

from src.common.types import PageText, ParsedDocument
from src.ingestion.pdf_text import ExtractionError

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
