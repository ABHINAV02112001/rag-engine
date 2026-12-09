"""Readers for the formats that have no pages: Markdown, plain text, HTML, DOCX and CSV.

Each reader follows the ``Parser`` interface and returns ONE page (page 1) holding the whole
document as Markdown. These formats are cited by the headings a chunk sits under, not by page
numbers (see ``Chunk.section``), so the single page number carries no meaning. A reader sets
``paginated = False``, which tells ``read_document`` not to run the scanned-PDF check on it.

  * Markdown: read as text. YAML front matter is set aside, "Title\\n=====" headings become "#".
  * Plain text: read as text, nothing else. It is cut into fixed-size chunks, like a PDF, because
    a "#" at the start of a line in a text file is not a heading.
  * HTML: trafilatura keeps the article and drops menus, footers, scripts and styles. We never
    give it a web address: it only ever sees the bytes of the file.
  * DOCX: python-docx walks the body in order. Headings, lists and tables become Markdown.
    (Docling's DOCX route was measured and rejected: it is built on python-docx and adds about
    9 times the download, 9 times the memory and 40 times the start-up time.)
  * CSV: decoded as a text file is, parsed with Python's own ``csv`` module (strict: a file
    that does not parse is refused). Each row becomes one line, its cells separated by " | ".
    The first row is the header when every cell in it is filled and none is a number. Cut by
    whole rows,
    with the header repeated at the top of every chunk (``chunk_csv``), and cited by file name
    and row range.

Safety:
  * A file over ``MAX_FILE_BYTES`` is refused. A DOCX that expands to too much data (a "zip
    bomb") is refused before anything is unpacked.
  * Nothing here opens a network connection, runs a script, or follows a link.
  * DOCX files are XML: python-docx does not expand external entities (checked by a test).
  * Error messages carry only counts and the kind of error, never document text.

Text that a reader read but deliberately left out (YAML front matter, DOCX headers and footers)
is returned in ``PageText.left_out``, like Docling's page headers, so it is not "lost".

Hidden text is removed by the ingestion scan (``src.ingestion.scan``): Markdown HTML comments,
HTML hidden by styles, DOCX hidden, white or tiny runs. Its characters are counted in
``PageText.hidden_characters`` and so in the document's ``characters_removed``.
"""

import codecs
import csv
import importlib.metadata
import io
import logging
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.interfaces import Parser
from src.common.types import PageText, ParsedDocument
from src.ingestion.chunking import (
    Chunk,
    Chunker,
    CsvLayout,
    Encoder,
    chunk_csv,
    chunk_pages,
    chunk_structured,
)
from src.ingestion.pdf_text import ExtractionError, PypdfParser
from src.ingestion.scan import (
    READER_VERSION,
    hidden_html_elements,
    outermost,
    remove_hidden_docx_runs,
    remove_html_comments,
    text_length,
)

# trafilatura and its helpers log details of the pages they read. Keep only real errors.
for _name in ("trafilatura", "courlan", "htmldate", "charset_normalizer"):
    logging.getLogger(_name).setLevel(logging.ERROR)

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # everything inside the zip, added up
MAX_DOCX_ENTRIES = 10_000

# An HTML page that is nearly all links and has fewer visible characters than this (not counting
# spaces) is a menu, not a document.
MENU_ONLY_MAX_CHARACTERS = 200
MENU_ONLY_LINK_SHARE = 0.9


# --- reading files safely --------------------------------------------------------------------


def read_limited(path: Path) -> bytes:
    """The bytes of a file, refusing files over the size limit. A missing file raises
    FileNotFoundError, as for PDFs."""
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ExtractionError(
                f"the file is too large ({size / 1e6:.0f} MB; the limit is "
                f"{MAX_FILE_BYTES // (1024 * 1024)} MB)"
            )
        return path.read_bytes()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ExtractionError(f"cannot read the file: {type(exc).__name__}") from None


# The longest byte-order marks first: UTF-32 little endian starts like UTF-16 little endian.
_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def decode_text(data: bytes) -> str:
    """Bytes to text: a byte-order mark decides, then UTF-8, then a guess (charset-normalizer,
    which trafilatura brings along). A file with NUL bytes and no byte-order mark is binary."""
    for bom, codec in _BOMS:
        if data.startswith(bom):
            try:
                return data.decode(codec)
            except UnicodeDecodeError:
                raise ExtractionError("the text could not be decoded") from None
    if b"\x00" in data[:8192]:
        raise ExtractionError("the file looks binary, not text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    from charset_normalizer import from_bytes

    best = from_bytes(data).best()
    if best is None:
        raise ExtractionError("the text encoding could not be determined")
    return str(best)


def read_text_file(path: Path) -> str:
    """The text of a file with line endings normalised to newlines. Never empty."""
    text = decode_text(read_limited(path)).replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ExtractionError("no extractable text")
    return text


def _one_page(
    text: str,
    left_out: str = "",
    hidden_characters: int = 0,
    hidden: dict | None = None,
    kept: dict | None = None,
) -> ParsedDocument:
    page = PageText(page=1, text=text, left_out=left_out, hidden_characters=hidden_characters)
    return ParsedDocument(pages=[page], hidden=dict(hidden or {}), kept=dict(kept or {}))


# --- Markdown and plain text -----------------------------------------------------------------

_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_SETEXT = re.compile(r"^\s{0,3}(=+|-{2,})\s*$")
_YAML_KEY = re.compile(r"^[A-Za-z_][\w.-]*\s*:")
FRONT_MATTER_MAX_LINES = 200


def split_front_matter(text: str) -> tuple[str, str]:
    """(front matter, the rest). Front matter is a block of YAML between two "---" lines at the
    very start; anything else that begins with "---" (a rule) is left alone."""
    if not text.startswith("---\n"):
        return "", text
    lines = text.split("\n")
    for end in range(1, min(len(lines), FRONT_MATTER_MAX_LINES)):
        if lines[end].rstrip() in ("---", "..."):
            inner = [line for line in lines[1:end] if line.strip()]
            if inner and _YAML_KEY.match(inner[0]):
                return "\n".join(lines[: end + 1]), "\n".join(lines[end + 1 :])
            return "", text
    return "", text


def convert_setext_headings(text: str) -> str:
    """ "Title" over "=====" becomes "# Title", over "-----" becomes "## Title". Code fences are
    left alone, and so is anything that is not a one-line paragraph."""
    lines = text.split("\n")
    out: list[str] = []
    fence = ""  # the opening fence while inside a code block
    i = 0
    while i < len(lines):
        line = lines[i]
        if fence:
            if line.strip() and set(line.strip()) == {fence[0]} and len(line.strip()) >= len(fence):
                fence = ""
            out.append(line)
            i += 1
            continue
        opening = _FENCE_OPEN.match(line)
        if opening:
            fence = opening.group(1)
            out.append(line)
            i += 1
            continue
        stripped = line.strip()
        underline = _SETEXT.match(lines[i + 1]) if i + 1 < len(lines) else None
        starts_paragraph = not out or not out[-1].strip()
        plain = (
            stripped
            and not stripped.startswith(("#", ">", "|", "-", "*", "+", "<"))
            and (not re.match(r"\d+[.)]\s", stripped))
        )
        if underline and starts_paragraph and plain:
            level = 1 if underline.group(1)[0] == "=" else 2
            out.append("#" * level + " " + stripped)
            i += 2
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


class MarkdownParser:
    """A Markdown file as one page of Markdown, with front matter set aside and HTML comments
    (outside code fences) removed as hidden text."""

    name = f"markdown reader {READER_VERSION}"
    paginated = False

    def parse(self, path: Path) -> ParsedDocument:
        front_matter, body = split_front_matter(read_text_file(path))
        body, removed = remove_html_comments(body)
        if not body.strip():
            raise ExtractionError("no extractable text (the file only has front matter)")
        hidden = {"comment": 1} if removed else {}
        return _one_page(convert_setext_headings(body), front_matter, removed, hidden)


class TextParser:
    """A plain text file as one page, exactly as written."""

    name = f"text reader {READER_VERSION}"
    paginated = False

    def parse(self, path: Path) -> ParsedDocument:
        return _one_page(read_text_file(path))


# --- HTML ------------------------------------------------------------------------------------

# Things a reader of the page never sees. Code (scripts, styles) is dropped without being
# counted; text hidden by an attribute or a style is counted as hidden text. Elements hidden by a
# <style> rule, font-size:0, opacity:0 or an off-screen position are found by the ingestion scan.
# (White text on a white background cannot be told apart from visible text here.)
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "  # the space is last, so translate() deletes it
_LOWER = "abcdefghijklmnopqrstuvwxyz"
_STYLE = f"translate(@style, '{_UPPER}', '{_LOWER}')"  # the style attribute, lower case, no spaces
_CODE = "//script | //style | //noscript | //template"
_HIDDEN = (
    "//*[@hidden] | //*[@aria-hidden='true']"
    f" | //*[contains({_STYLE}, 'display:none')]"
    f" | //*[contains({_STYLE}, 'visibility:hidden')]"
)
_TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


def _drop_keeping_tail(element: Any) -> None:
    """Remove an element but keep the text that follows it (that text is not hidden)."""
    parent = element.getparent()
    if parent is None:
        return
    tail = element.tail
    if tail:
        previous = element.getprevious()
        if previous is not None:
            previous.tail = (previous.tail or "") + tail
        else:
            parent.text = (parent.text or "") + tail
    parent.remove(element)


def _cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def tidy_tables(markdown: str) -> str:
    """trafilatura writes a table caption as a one-cell header row and then repeats the
    separator line before the real header row. Move the caption above the table and drop the
    extra separator, so the table is an ordinary header, separator and rows."""
    lines = markdown.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 3 < len(lines)
            and lines[i].startswith("|")
            and _TABLE_SEPARATOR.match(lines[i + 1])
            and lines[i + 2].startswith("|")
            and _TABLE_SEPARATOR.match(lines[i + 3])
        ):
            caption_row = _cells(lines[i])
            if caption_row[0] and not any(caption_row[1:]):
                out.extend([caption_row[0], lines[i + 2], lines[i + 3]])
                i += 4
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


class HtmlParser:
    """An HTML file as the Markdown of its main content."""

    name = f"trafilatura {importlib.metadata.version('trafilatura')} reader {READER_VERSION}"
    paginated = False

    def parse(self, path: Path) -> ParsedDocument:
        import trafilatura
        from trafilatura.utils import load_html

        data = read_limited(path)
        try:
            tree = load_html(data)
        except Exception as exc:
            raise ExtractionError(f"cannot read the HTML: {type(exc).__name__}") from None
        if tree is None:
            raise ExtractionError("no extractable text")
        # Read the <style> rules before any <style> element is dropped.
        code = tree.xpath(_CODE)
        hidden = [
            e
            for e in outermost([*tree.xpath(_HIDDEN), *hidden_html_elements(tree)])
            if not any(a in code for a in e.iterancestors())
        ]
        hidden_characters = sum(text_length(e) for e in hidden)
        for element in [*code, *hidden]:
            _drop_keeping_tail(element)

        title = " ".join((tree.findtext(".//title") or "").split())
        # Counted without spaces, so the gaps between two links do not count against the share.
        visible = "".join(tree.text_content().split())
        in_links = sum(len("".join(a.text_content().split())) for a in tree.iter("a"))
        if (
            visible
            and len(visible) < MENU_ONLY_MAX_CHARACTERS
            and in_links / len(visible) >= MENU_ONLY_LINK_SHARE
        ):
            raise ExtractionError("the page only contains links or a menu")

        try:
            extracted = trafilatura.extract(
                tree,
                output_format="markdown",
                include_tables=True,
                include_links=False,
                include_images=False,
                include_comments=False,
                with_metadata=False,
            )
        except Exception as exc:
            raise ExtractionError(f"cannot read the HTML: {type(exc).__name__}") from None
        if not extracted or not extracted.strip():
            raise ExtractionError("no extractable text")
        text = tidy_tables(extracted.strip())
        if title and not re.search(r"^#{1,6}\s", text, flags=re.MULTILINE):
            text = f"# {title}\n\n{text}"  # no heading in the page: the title names it
        return _one_page(text, "", hidden_characters, {"element": len(hidden)} if hidden else {})


# --- DOCX ------------------------------------------------------------------------------------

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def _w(tag: str) -> str:
    return f"{{{_W}}}{tag}"


_SKIPPED = {_w("del"), f"{{{_MC}}}Fallback", _w("instrText")}  # deleted, duplicate, field codes


def _text(element: Any) -> str:
    """All the text under an element, in order. Text a tracked change deleted is left out,
    text it inserted is kept, and a text box is read once (not again from its fallback)."""
    parts: list[str] = []

    def walk(node: Any) -> None:
        for child in node:
            tag = child.tag
            if tag in _SKIPPED:
                continue
            if tag == _w("t"):
                parts.append(child.text or "")
            elif tag in (_w("tab"), _w("br"), _w("cr")):
                parts.append(" ")
            elif tag == _w("noBreakHyphen"):
                parts.append("-")
            elif isinstance(tag, str):
                walk(child)

    walk(element)
    return " ".join("".join(parts).split())


def _styles(document: Any) -> Any | None:
    """The w:styles element of a document, or None if it has no styles part."""
    for rel in document.part.rels.values():
        if rel.reltype.endswith("/styles") and not rel.is_external:
            return rel.target_part.element
    return None


def _blocks(parent: Any):
    """The paragraphs and tables under ``parent`` in order, looking inside content controls."""
    for child in parent:
        if child.tag in (_w("p"), _w("tbl")):
            yield child
        elif child.tag == _w("sdt"):
            content = child.find(_w("sdtContent"))
            if content is not None:
                yield from _blocks(content)


def _heading_level(paragraph: Any) -> int:
    """1 to 6 for a heading or title, 0 for anything else. Word's style ids ("Heading2") are
    the same in every language."""
    properties = paragraph.find(_w("pPr"))
    if properties is None:
        return 0
    style = properties.find(_w("pStyle"))
    style_id = style.get(_w("val"), "") if style is not None else ""
    match = re.fullmatch(r"(?i)heading\s?([1-9])", style_id)
    if match:
        return min(int(match.group(1)), 6)
    if style_id.lower() == "title":
        return 1
    outline = properties.find(_w("outlineLvl"))
    if outline is not None:
        try:
            level = int(outline.get(_w("val"), "9"))
        except ValueError:
            return 0
        if 0 <= level <= 8:
            return min(level + 1, 6)
    return 0


def _list_marker(paragraph: Any) -> str:
    """The Markdown start of a list item ("- " or "1. ", indented by its level), or ""."""
    properties = paragraph.find(_w("pPr"))
    if properties is None:
        return ""
    style = properties.find(_w("pStyle"))
    style_id = (style.get(_w("val"), "") if style is not None else "").lower()
    numbering = properties.find(_w("numPr"))
    if numbering is None and not style_id.startswith("list"):
        return ""
    level = 0
    if numbering is not None:
        ilvl = numbering.find(_w("ilvl"))
        if ilvl is not None:
            try:
                level = max(0, min(int(ilvl.get(_w("val"), "0")), 8))
            except ValueError:
                level = 0
    marker = "1. " if style_id.startswith("listnumber") else "- "
    return "  " * level + marker


def _plain_cell_text(cell: Any) -> str:
    """The text of a cell. A table nested inside it is flattened, cell by cell with spaces
    between them, so the words of neighbouring cells are never glued together."""
    parts: list[str] = []
    for child in cell:
        if child.tag == _w("p"):
            parts.append(_text(child))
        elif child.tag == _w("tbl"):
            for row in child:
                parts.extend(_plain_cell_text(c) for c in row if c.tag == _w("tc"))
    return " ".join(part for part in parts if part)


def _cell_text(cell: Any) -> str:
    return _plain_cell_text(cell).replace("|", "\\|")  # a pipe would end the cell


def _table(table: Any) -> str:
    """A pipe table. The first row is the header. A cell merged across columns is written once
    and the columns it covers are left empty."""
    rows: list[list[str]] = []
    for row in table:
        if row.tag != _w("tr"):
            continue
        cells: list[str] = []
        for cell in row:
            if cell.tag != _w("tc"):
                continue
            cells.append(_cell_text(cell))
            span = cell.find(f"{_w('tcPr')}/{_w('gridSpan')}")
            if span is not None:
                try:
                    cells.extend([""] * (int(span.get(_w("val"), "1")) - 1))
                except ValueError:
                    pass
        rows.append(cells)
    if not rows or not any(any(cells) for cells in rows):
        return ""
    width = max(len(cells) for cells in rows)
    lines = ["| " + " | ".join(cells + [""] * (width - len(cells))) + " |" for cells in rows]
    lines.insert(1, "|" + "---|" * width)
    return "\n".join(lines)


class DocxParser:
    """A DOCX file as Markdown: headings, lists and tables in reading order.

    Hidden runs (``w:vanish``), white runs and runs of 1 point or less are removed first, set on
    the run or through its styles (see ``src.ingestion.scan``). Not read: footnotes, comments
    and pictures (there is no OCR). A DOCX that is only pictures is refused with a message that
    says so. Headers and footers are set aside as left-out text.
    """

    name = f"python-docx {importlib.metadata.version('python-docx')} reader {READER_VERSION}"
    paginated = False

    def parse(self, path: Path) -> ParsedDocument:
        import docx

        read_limited(path)  # size limit, and FileNotFoundError for a missing file
        try:
            with zipfile.ZipFile(path) as archive:
                entries = archive.infolist()
        except Exception as exc:
            raise ExtractionError(f"cannot open DOCX: {type(exc).__name__}") from None
        if (
            len(entries) > MAX_DOCX_ENTRIES
            or sum(entry.file_size for entry in entries) > MAX_DOCX_UNCOMPRESSED_BYTES
        ):
            raise ExtractionError("the DOCX expands to too much data")
        try:
            document = docx.Document(str(path))
            body = document.element.body
            hidden_characters, hidden_runs, kept_runs = remove_hidden_docx_runs(
                body, _styles(document)
            )
            blocks: list[str] = []
            in_list = False
            for element in _blocks(body):
                if element.tag == _w("tbl"):
                    rendered = _table(element)
                    if rendered:
                        blocks.append(rendered)
                    in_list = False
                    continue
                text = _text(element)
                if not text:
                    continue
                level = _heading_level(element)
                marker = "" if level else _list_marker(element)
                if level:
                    blocks.append("#" * level + " " + text)
                elif marker:
                    if in_list:
                        blocks[-1] += "\n" + marker + text  # items of one list stay together
                    else:
                        blocks.append(marker + text)
                else:
                    blocks.append(text)
                in_list = bool(marker)
            images = sum(1 for _ in body.iter(_w("drawing"), _w("pict")))
            left_out = self._headers_and_footers(document)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"cannot read the DOCX: {type(exc).__name__}") from None

        if not blocks:
            if images:
                raise ExtractionError(
                    f"no extractable text: the document only has {images} pictures "
                    "(pictures are not read, there is no OCR)"
                )
            raise ExtractionError("no extractable text")
        return _one_page(
            "\n\n".join(blocks), left_out, hidden_characters, dict(hidden_runs), dict(kept_runs)
        )

    @staticmethod
    def _headers_and_footers(document: Any) -> str:
        seen: list[str] = []
        for section in document.sections:
            for part in (
                section.header,
                section.footer,
                section.first_page_header,
                section.first_page_footer,
                section.even_page_header,
                section.even_page_footer,
            ):
                if part.is_linked_to_previous:
                    continue
                text = " ".join(p.text for p in part.paragraphs if p.text.strip()).strip()
                if text and text not in seen:
                    seen.append(text)
        return "\n".join(seen)


# --- CSV -------------------------------------------------------------------------------------

# A cell that looks like a number, an amount, a percentage or a date: digits with only signs,
# separators and currency marks around them.
_NUMBER_LIKE = re.compile(r"^[\s$\u20ac\u00a3%+\-.,/:0-9]*[0-9][\s$\u20ac\u00a3%+\-.,/:0-9]*$")


def csv_rows(text: str) -> list[tuple[int, list[str]]]:
    """The rows of a CSV text with their row numbers (1-based, as a spreadsheet counts them,
    blank rows included in the count but not returned). Raises ExtractionError if the text does
    not parse as CSV."""
    rows: list[tuple[int, list[str]]] = []
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        for number, cells in enumerate(reader, 1):
            if any(cell.strip() for cell in cells):
                rows.append((number, cells))
    except csv.Error:
        raise ExtractionError("the file does not parse as CSV") from None
    if not rows:
        raise ExtractionError("no extractable text")
    return rows


def csv_line(cells: list[str]) -> str:
    """One row as one line: each cell's whitespace (line breaks included) collapsed, a "|" in a
    cell escaped, and the cells separated by " | "."""
    return " | ".join(" ".join(cell.split()).replace("|", "\\|") for cell in cells)


def csv_has_header(first_row: list[str]) -> bool:
    """Whether the first row is a header: every cell filled and none a number (or an amount, a
    percentage or a date). A guess, made to lean towards a header: repeating a data row costs a
    line of room, while losing a real header loses the meaning of every column."""
    cells = [cell.strip() for cell in first_row]
    return all(cells) and not any(_NUMBER_LIKE.match(cell) for cell in cells)


class CsvParser:
    """A CSV file as one page of lines, one a row. ``layout`` keeps which line is the header and
    each line's row number, for ``chunk``; a new parser is made for every file."""

    name = f"csv reader {READER_VERSION}"
    paginated = False

    def __init__(self) -> None:
        self.layout = CsvLayout(header=False, rows=())

    def parse(self, path: Path) -> ParsedDocument:
        text = read_text_file(path)
        rows = csv_rows(text)
        header = len(rows) > 1 and csv_has_header(rows[0][1])
        self.layout = CsvLayout(header=header, rows=tuple(number for number, _ in rows))
        return _one_page("\n".join(csv_line(cells) for _, cells in rows))

    def chunk(self, pages: Sequence[tuple[int, str]], encoder: Encoder) -> list[Chunk]:
        return chunk_csv(pages, encoder, self.layout)


# --- which reader for which file -------------------------------------------------------------


@dataclass(frozen=True)
class FormatReader:
    """How to read and cut one kind of file, and what to record in documents.source_format."""

    source_format: str
    parser: Parser
    chunker: Chunker


def reader_for(path: Path) -> FormatReader:
    """The reader for a file, chosen by its extension. Raises ExtractionError for other types."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return FormatReader("pdf", PypdfParser(), chunk_pages)
    if suffix in (".md", ".markdown"):
        return FormatReader("markdown", MarkdownParser(), chunk_structured)
    if suffix == ".txt":
        return FormatReader("text", TextParser(), chunk_pages)
    if suffix in (".html", ".htm"):
        return FormatReader("html", HtmlParser(), chunk_structured)
    if suffix == ".docx":
        return FormatReader("docx", DocxParser(), chunk_structured)
    if suffix == ".csv":
        parser = CsvParser()
        return FormatReader("csv", parser, parser.chunk)
    raise ExtractionError(f"unsupported file type: {suffix or 'no extension'}")
