"""Tests for the Markdown, plain text, HTML, DOCX and CSV readers. Every sample file is built here,
inside the test, from a few lines of text: no fixture files are committed."""

import codecs
import io
import socket
import zipfile
from pathlib import Path

import docx
import pytest
from lxml import etree
from PIL import Image

from src.common.types import PageText
from src.ingestion import formats
from src.ingestion.chunking import CsvLayout, chunk_csv, chunk_pages, chunk_structured
from src.ingestion.corpus import CorpusDocument
from src.ingestion.formats import (
    CsvParser,
    DocxParser,
    HtmlParser,
    MarkdownParser,
    TextParser,
    convert_setext_headings,
    csv_has_header,
    csv_line,
    csv_rows,
    decode_text,
    reader_for,
    split_front_matter,
    tidy_tables,
)
from src.ingestion.ingest import prepare_document
from src.ingestion.parsers import read_document
from src.ingestion.pdf_text import ExtractionError, PypdfParser
from tests.test_ingestion_chunking import WordEncoder

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
SENTENCE = "The team reviewed the plan and agreed on the next steps for the project. "


def write(tmp_path: Path, name: str, content: str | bytes) -> Path:
    path = tmp_path / name
    if isinstance(content, str):
        content = content.encode("utf-8")
    path.write_bytes(content)
    return path


def text_of(parser, path: Path) -> str:
    return parser.parse(path).pages[0].text


def separators(text: str) -> int:
    """How many table separator lines (|---|---|) a text has."""
    return sum(1 for line in text.splitlines() if line.startswith("|---"))


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to open a connection while this is active fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("a reader tried to use the network")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


# --- which reader for which file ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source_format", "chunker"),
    [
        ("a.pdf", "pdf", chunk_pages),
        ("a.PDF", "pdf", chunk_pages),
        ("a.md", "markdown", chunk_structured),
        ("a.markdown", "markdown", chunk_structured),
        ("a.txt", "text", chunk_pages),
        ("a.html", "html", chunk_structured),
        ("a.HTM", "html", chunk_structured),
        ("a.docx", "docx", chunk_structured),
    ],
)
def test_the_extension_chooses_the_reader_and_the_chunker(name, source_format, chunker) -> None:
    reader = reader_for(Path(name))
    assert reader.source_format == source_format and reader.chunker is chunker


@pytest.mark.parametrize("name", ["a.doc", "a.docm", "a.rtf", "a.xlsx", "a", "archive.tar.gz"])
def test_other_file_types_are_refused_with_a_clear_message(name) -> None:
    with pytest.raises(ExtractionError, match="unsupported file type"):
        reader_for(Path(name))


def test_pdfs_still_use_pypdf_and_the_pages_check() -> None:
    reader = reader_for(Path("a.pdf"))
    assert isinstance(reader.parser, PypdfParser)
    assert getattr(reader.parser, "paginated", True) is True


def test_the_readers_for_formats_without_pages_say_so_and_have_versioned_names() -> None:
    for parser in (MarkdownParser(), TextParser(), HtmlParser(), DocxParser()):
        assert parser.paginated is False
        assert f"reader {formats.READER_VERSION}" in parser.name
    assert HtmlParser.name.startswith("trafilatura ") and DocxParser.name.startswith("python-docx ")


# --- reading files safely, for every reader -------------------------------------------------

PARSERS = [MarkdownParser, TextParser, HtmlParser, DocxParser]


@pytest.mark.parametrize("parser_class", PARSERS)
def test_a_missing_file_raises_file_not_found_like_a_pdf(tmp_path, parser_class) -> None:
    with pytest.raises(FileNotFoundError):
        parser_class().parse(tmp_path / "gone.bin")


@pytest.mark.parametrize("parser_class", PARSERS)
def test_a_file_over_the_size_limit_is_refused(tmp_path, monkeypatch, parser_class) -> None:
    monkeypatch.setattr(formats, "MAX_FILE_BYTES", 50)
    path = write(tmp_path, "big.bin", b"x" * 51)
    with pytest.raises(ExtractionError, match="too large"):
        parser_class().parse(path)


@pytest.mark.parametrize("parser_class", [MarkdownParser, TextParser, HtmlParser])
def test_an_empty_file_is_refused(tmp_path, parser_class) -> None:
    with pytest.raises(ExtractionError, match="no extractable text"):
        parser_class().parse(write(tmp_path, "empty.txt", b""))


@pytest.mark.parametrize("parser_class", [MarkdownParser, TextParser])
def test_a_file_of_only_whitespace_is_refused(tmp_path, parser_class) -> None:
    with pytest.raises(ExtractionError, match="no extractable text"):
        parser_class().parse(write(tmp_path, "blank.txt", " \n\t\r\n  \n"))


# --- decoding text -------------------------------------------------------------------------


def test_utf8_with_and_without_a_byte_order_mark() -> None:
    assert decode_text("Café 日本語".encode()) == "Café 日本語"
    assert decode_text(codecs.BOM_UTF8 + "Café".encode()) == "Café"  # the mark is not kept


def test_utf16_with_a_byte_order_mark() -> None:
    data = codecs.BOM_UTF16_LE + "Café au lait".encode("utf-16-le")
    assert decode_text(data) == "Café au lait"


def test_an_old_single_byte_encoding_is_detected() -> None:
    text = "Le café est servi très chaud, avec du lait et un peu de sucre, à la française. " * 3
    assert "café" in decode_text(text.encode("latin-1"))


def test_a_binary_file_is_refused() -> None:
    with pytest.raises(ExtractionError, match="binary"):
        decode_text(b"MZ\x90\x00\x03\x00\x00\x00 not text at all")


def test_the_error_for_undecodable_text_never_contains_the_text() -> None:
    with pytest.raises(ExtractionError) as info:
        decode_text(codecs.BOM_UTF16_LE + b"\x00\xd8 SECRET-WORDS")  # a broken surrogate
    assert "SECRET" not in str(info.value)


def test_line_endings_become_newlines(tmp_path) -> None:
    path = write(tmp_path, "a.txt", b"one\r\ntwo\rthree\nfour")
    assert text_of(TextParser(), path) == "one\ntwo\nthree\nfour"


# --- plain text -----------------------------------------------------------------------------


def test_plain_text_comes_back_exactly_and_a_hash_line_stays_text(tmp_path) -> None:
    body = "# not a heading\n| nor a table |\n\nSecond paragraph."
    result = TextParser().parse(write(tmp_path, "a.txt", body))
    assert result.pages == [PageText(page=1, text=body)]


def test_plain_text_is_cut_into_fixed_chunks_on_one_page(tmp_path) -> None:
    path = write(tmp_path, "a.txt", " ".join(f"w{i}" for i in range(2000)))
    reader = reader_for(path)
    read = read_document(reader.parser, path)
    chunks = reader.chunker([(p.page, p.text) for p in read.pages], WordEncoder())
    assert len(chunks) == 3 and all(c.pages == (1,) and c.section == () for c in chunks)


# --- Markdown ---------------------------------------------------------------------------------


def test_markdown_comes_back_as_one_page(tmp_path) -> None:
    body = "# Title\n\nSome words here.\n\n## Part\n\nMore words."
    result = MarkdownParser().parse(write(tmp_path, "a.md", body))
    assert result.pages == [PageText(page=1, text=body)]


def test_front_matter_is_set_aside_as_left_out_text(tmp_path) -> None:
    path = write(tmp_path, "a.md", "---\ntitle: Notes\ntags: [a, b]\n---\n# Heading\n\nBody text.")
    page = MarkdownParser().parse(path).pages[0]
    assert page.text == "# Heading\n\nBody text."
    assert page.left_out == "---\ntitle: Notes\ntags: [a, b]\n---"


def test_a_rule_at_the_top_is_not_mistaken_for_front_matter() -> None:
    text = "---\nThis is a sentence, not a key.\n---\nMore text."
    assert split_front_matter(text) == ("", text)
    assert split_front_matter("---\nnever closed: yes\nbody") == (
        "",
        "---\nnever closed: yes\nbody",
    )


def test_a_file_that_is_only_front_matter_is_refused(tmp_path) -> None:
    with pytest.raises(ExtractionError, match="front matter"):
        MarkdownParser().parse(write(tmp_path, "a.md", "---\ntitle: Notes\n---\n"))


def test_underlined_headings_become_hash_headings() -> None:
    text = "Main title\n==========\n\nIntro.\n\nSecond part\n-----------\n\nBody."
    assert convert_setext_headings(text) == "# Main title\n\nIntro.\n\n## Second part\n\nBody."


def test_underlines_are_left_alone_in_code_lists_tables_and_longer_paragraphs() -> None:
    fenced = "```\nTitle\n=====\n```"
    assert convert_setext_headings(fenced) == fenced
    for text in (
        "- item\n---",
        "| a | b |\n---",
        "First line\nsecond line\n-----",
        "text\n\n---\n\nmore",
    ):
        assert convert_setext_headings(text) == text


def test_an_underlined_heading_gives_a_section_path(tmp_path) -> None:
    path = write(
        tmp_path, "a.md", "Report\n======\n\nIntro words.\n\nResults\n-------\n\nFindings."
    )
    read = read_document(MarkdownParser(), path)
    chunks = chunk_structured([(1, read.pages[0].text)], WordEncoder())
    assert [c.section for c in chunks] == [("Report",), ("Report", "Results")]
    assert all(c.pages == (1,) for c in chunks)


def test_a_five_word_markdown_note_is_stored_not_called_scanned(tmp_path) -> None:
    read = read_document(MarkdownParser(), write(tmp_path, "a.md", "Call Sam on Monday."))
    assert read.report.pages_without_text == 0 and read.pages[0].text == "Call Sam on Monday."


def test_a_hash_line_in_a_markdown_code_block_is_not_a_section(tmp_path) -> None:
    body = "# Guide\n\nRun it:\n\n```bash\n# install first\npip install thing\n```\n\nDone."
    chunks = chunk_structured(
        [(1, text_of(MarkdownParser(), write(tmp_path, "a.md", body)))], WordEncoder()
    )
    assert [c.section for c in chunks] == [("Guide",)]


def test_markdown_reading_does_not_use_the_network(tmp_path, no_network) -> None:
    path = write(tmp_path, "a.md", "# T\n\n![x](http://example.com/a.png) [l](http://example.com)")
    assert "example.com" in text_of(MarkdownParser(), path)  # the text stays, nothing is fetched


# --- HTML ---------------------------------------------------------------------------------------

ARTICLE = """
<h1>Quarterly report</h1>
<p>The company grew revenue by twelve percent during the quarter, driven mainly by strong demand
in the northern region. Management expects the trend to continue through the second half of the
year, although supply costs remain a risk that the board is watching closely.</p>
<h2>Results by region</h2>
<p>The table below shows revenue for each region in millions of dollars. The northern region
contributed the largest share, while the western region was flat compared with the prior year.</p>
<table>
<caption>Revenue by region</caption>
<tr><th>Region</th><th>Q1</th><th>Q2</th></tr>
<tr><td>North</td><td>120</td><td>134</td></tr>
<tr><td>West</td><td>80</td><td>80</td></tr>
</table>
<h2>Outlook</h2>
<ul><li>ARTICLE-ITEM-ONE hiring continues</li><li>ARTICLE-ITEM-TWO new warehouse opens</li></ul>
<p>In closing, ARTICLE-CLOSING the board approved the plan unanimously.</p>
"""

FULL_PAGE = f"""<!DOCTYPE html><html><head><title>Quarterly report - ExampleCorp</title>
<style>.menu {{ color: red; }} /* STYLE-TEXT */</style>
<script>var tracking = "SCRIPT-TEXT"; track();</script></head>
<body>
<!-- COMMENT-TEXT: remember to update -->
<div class="cookie-banner">COOKIE-BANNER We use cookies. Accept all cookies</div>
<header><nav><ul><li><a href="/">MENU-Home</a></li><li><a href="/p">MENU-Products</a></li>
<li><a href="/pricing">MENU-Pricing</a></li><li><a href="/c">MENU-Contact</a></li>
</ul></nav></header>
<aside>ASIDE-Subscribe to our newsletter and follow us on social media</aside>
<main><article>{ARTICLE}</article></main>
<footer>FOOTER-Copyright 2026 ExampleCorp. <a href="/privacy">FOOTER-Privacy Policy</a> |
<a href="/terms">FOOTER-Terms of Use</a></footer>
<noscript>NOSCRIPT-Please enable JavaScript</noscript>
</body></html>"""


def article_page(extra: str) -> str:
    """A page whose article has enough text to be recognised, with ``extra`` html inside it."""
    return (
        "<html><head><title>Guide</title></head><body><nav><a href='/'>MENU-Home</a></nav>"
        f"<article><h1>Guide</h1><p>{SENTENCE * 5}</p>{extra}<p>{SENTENCE * 3}</p></article>"
        "</body></html>"
    )


def test_the_article_is_kept_and_the_menu_footer_script_style_and_comment_are_not(tmp_path):
    text = text_of(HtmlParser(), write(tmp_path, "a.html", FULL_PAGE))
    for kept in (
        "Quarterly report",
        "Results by region",
        "Outlook",
        "northern region",
        "ARTICLE-ITEM-ONE",
        "ARTICLE-CLOSING",
        "North",
        "134",
    ):
        assert kept in text
    for gone in (
        "MENU-",
        "FOOTER-",
        "ASIDE-",
        "SCRIPT-TEXT",
        "STYLE-TEXT",
        "COMMENT-TEXT",
        "COOKIE-BANNER",
        "NOSCRIPT-",
    ):
        assert gone not in text


def test_headings_and_lists_come_out_as_markdown_with_a_section_path(tmp_path):
    path = write(tmp_path, "a.html", FULL_PAGE)
    text = text_of(HtmlParser(), path)
    assert "# Quarterly report" in text and "## Results by region" in text
    assert "- ARTICLE-ITEM-ONE hiring continues" in text
    chunks = chunk_structured([(1, text)], WordEncoder())
    assert ("Quarterly report", "Outlook") in {c.section for c in chunks}


def test_a_table_with_a_caption_is_one_ordinary_table_with_the_caption_above_it(tmp_path):
    text = text_of(HtmlParser(), write(tmp_path, "a.html", FULL_PAGE))
    lines = text.splitlines()
    start = lines.index("Revenue by region")  # the caption is a line of its own
    assert lines[start + 1].startswith("| Region")
    assert lines[start + 2].startswith("|---")
    assert lines[start + 3].startswith("| North") and lines[start + 4].startswith("| West")
    assert separators(text) == 1  # one separator, not two


def test_the_caption_table_is_kept_whole_as_one_chunk(tmp_path):
    text = text_of(HtmlParser(), write(tmp_path, "a.html", FULL_PAGE))
    chunks = chunk_structured([(1, text)], WordEncoder())
    table = [c for c in chunks if "| North" in c.text]
    assert len(table) == 1 and "| West" in table[0].text and "Revenue by region" in table[0].text


def test_tidy_tables_only_touches_a_caption_row_followed_by_a_second_separator() -> None:
    plain = "| Item | Cost |\n|---|---|\n| Pen | 2 |"
    assert tidy_tables(plain) == plain
    two_cells = "| A | B |\n|---|---|\n| C | D |\n|---|---|\n| E | F |"
    assert tidy_tables(two_cells) == two_cells  # the first row is not a one-cell caption
    captioned = "| Caption |  |\n|---|---|\n| Item | Cost |\n|---|---|\n| Pen | 2 |"
    assert tidy_tables(captioned) == "Caption\n| Item | Cost |\n|---|---|\n| Pen | 2 |"


def test_a_page_with_only_a_menu_is_refused(tmp_path) -> None:
    html = (
        "<html><body><nav><ul><li><a href='/'>Home</a></li><li><a href='/p'>Products</a></li>"
        "<li><a href='/c'>Contact</a></li></ul></nav></body></html>"
    )
    with pytest.raises(ExtractionError, match="only contains links or a menu"):
        HtmlParser().parse(write(tmp_path, "a.html", html))


def test_two_links_with_only_a_space_between_them_are_a_menu(tmp_path) -> None:
    html = "<html><body><a href='/'>Home</a> <a href='/b'>Blog</a></body></html>"
    with pytest.raises(ExtractionError, match="only contains links or a menu"):
        HtmlParser().parse(write(tmp_path, "a.html", html))


def test_a_short_page_with_a_link_in_a_sentence_is_not_mistaken_for_a_menu(tmp_path) -> None:
    html = (
        "<html><body><h1>Notes</h1><p>Version two fixes the login bug. Read the "
        "<a href='/log'>change log</a> before you upgrade to it today.</p></body></html>"
    )
    assert "login bug" in text_of(HtmlParser(), write(tmp_path, "a.html", html))


@pytest.mark.parametrize("html", ["<html></html>", "<html><body></body></html>", "   "])
def test_an_html_page_with_nothing_in_it_is_refused(tmp_path, html) -> None:
    with pytest.raises(ExtractionError, match="no extractable text"):
        HtmlParser().parse(write(tmp_path, "a.html", html))


def test_a_page_with_only_a_heading_is_kept_as_that_heading(tmp_path) -> None:
    text = text_of(
        HtmlParser(), write(tmp_path, "a.html", "<html><body><h1>Lonely</h1></body></html>")
    )
    assert "Lonely" in text


def test_a_short_page_with_no_heading_marks_gets_its_title_as_the_heading(tmp_path) -> None:
    html = (
        "<html><head><title>Notes</title></head><body><h1>Release notes</h1>"
        "<p>Version two fixes the login bug. It also speeds up search. Upgrade when "
        "convenient.</p></body></html>"
    )
    text = text_of(HtmlParser(), write(tmp_path, "a.html", html))
    assert text.startswith("# Notes\n\n") and "login bug" in text


def test_hidden_elements_are_dropped_but_the_text_after_them_stays(tmp_path) -> None:
    extra = (
        "<p style='display:none'>HIDDEN-DISPLAYNONE</p><p aria-hidden='true'>HIDDEN-ARIA</p>"
        "<p hidden>HIDDEN-ATTR</p><p style='VISIBILITY: Hidden'>HIDDEN-VISIBILITY</p>"
        "<p>Before <span hidden>HIDDEN-SPAN</span> TAIL-TEXT stays visible.</p>"
    )
    text = text_of(HtmlParser(), write(tmp_path, "a.html", article_page(extra)))
    assert "HIDDEN" not in text and "TAIL-TEXT stays visible" in text


def test_page_without_article_tags_still_drops_the_menu(tmp_path) -> None:
    html = (
        "<html><body><div class='menu'><a href='/'>MENU-Home</a> <a href='/a'>MENU-About</a>"
        f"</div><div id='content'><h1>Guide</h1><p>{SENTENCE * 6}</p><h2>Step two</h2>"
        f"<p>{SENTENCE * 6}</p></div><div id='bottom'>FOOTER-Contact us | Privacy</div>"
        "</body></html>"
    )
    text = text_of(HtmlParser(), write(tmp_path, "a.html", html))
    assert "## Step two" in text and "MENU-" not in text and "FOOTER-" not in text


def test_html_in_an_old_encoding_is_decoded(tmp_path) -> None:
    html = (
        "<html><body><article><h1>Café menu</h1><p>"
        + "Le café est servi chaud. " * 20
        + "</p></article></body></html>"
    )
    text = text_of(HtmlParser(), write(tmp_path, "a.html", html.encode("latin-1")))
    assert "Café menu" in text and "�" not in text


def test_html_reading_never_uses_the_network(tmp_path, no_network) -> None:
    extra = (
        "<img src='http://example.com/a.png'><link rel='stylesheet' href='http://example.com/s.css'>"
        "<p><a href='http://example.com/next'>Next page</a> and more words follow here.</p>"
    )
    html = article_page(extra).replace("<head>", "<head><base href='http://example.com/'>")
    assert "Guide" in text_of(HtmlParser(), write(tmp_path, "a.html", html))


# --- DOCX ---------------------------------------------------------------------------------------


def save(tmp_path: Path, document, name: str = "a.docx") -> Path:
    path = tmp_path / name
    document.save(path)
    return path


def picture() -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), (200, 30, 30)).save(buffer, "PNG")
    buffer.seek(0)
    return buffer


def test_headings_paragraphs_lists_and_tables_become_markdown_in_order(tmp_path) -> None:
    document = docx.Document()
    document.add_heading("Annual report", level=1)
    document.add_paragraph("Intro text.")
    document.add_heading("Results", level=2)
    document.add_paragraph("First item", style="List Bullet")
    document.add_paragraph("Second item", style="List Bullet")
    table = document.add_table(rows=3, cols=2)
    for row, values in enumerate([("Region", "Q1"), ("North", "120"), ("West", "80")]):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    document.add_paragraph("Closing words.")
    assert text_of(DocxParser(), save(tmp_path, document)) == (
        "# Annual report\n\nIntro text.\n\n## Results\n\n- First item\n- Second item\n\n"
        "| Region | Q1 |\n|---|---|\n| North | 120 |\n| West | 80 |\n\nClosing words."
    )


def test_a_title_and_deep_headings_are_capped_at_six(tmp_path) -> None:
    document = docx.Document()
    document.add_paragraph("The title", style="Title")
    document.add_heading("Deep", level=9)
    text = text_of(DocxParser(), save(tmp_path, document))
    assert text == "# The title\n\n###### Deep"


def test_numbered_and_nested_list_items(tmp_path) -> None:
    document = docx.Document()
    document.add_paragraph("one", style="List Number")
    document.add_paragraph("two", style="List Number")
    nested = document.add_paragraph("child", style="List Bullet")
    properties = nested._p.get_or_add_pPr()
    numbering = etree.SubElement(properties, f"{{{W}}}numPr")
    etree.SubElement(numbering, f"{{{W}}}ilvl").set(f"{{{W}}}val", "1")
    etree.SubElement(numbering, f"{{{W}}}numId").set(f"{{{W}}}val", "1")
    assert text_of(DocxParser(), save(tmp_path, document)) == "1. one\n1. two\n  - child"


def test_a_paragraph_with_an_outline_level_is_a_heading(tmp_path) -> None:
    document = docx.Document()
    paragraph = document.add_paragraph("Custom heading")
    properties = paragraph._p.get_or_add_pPr()
    etree.SubElement(properties, f"{{{W}}}outlineLvl").set(f"{{{W}}}val", "1")
    assert text_of(DocxParser(), save(tmp_path, document)) == "## Custom heading"


def test_inserted_text_from_tracked_changes_is_kept_and_deleted_text_is_not(tmp_path) -> None:
    document = docx.Document()
    paragraph = document.add_paragraph("Kept text. ")
    inserted = etree.SubElement(paragraph._p, f"{{{W}}}ins", {f"{{{W}}}id": "1"})
    etree.SubElement(etree.SubElement(inserted, f"{{{W}}}r"), f"{{{W}}}t").text = "INSERTED text."
    deleted = etree.SubElement(paragraph._p, f"{{{W}}}del", {f"{{{W}}}id": "2"})
    etree.SubElement(etree.SubElement(deleted, f"{{{W}}}r"), f"{{{W}}}delText").text = "DELETED."
    assert text_of(DocxParser(), save(tmp_path, document)) == "Kept text. INSERTED text."


def test_a_table_cell_merged_across_columns_is_written_once(tmp_path) -> None:
    document = docx.Document()
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "MERGED"
    table.cell(0, 2).text = "c"
    for column in range(3):
        table.cell(1, column).text = f"r1c{column}"
    text = text_of(DocxParser(), save(tmp_path, document))
    assert text == "| MERGED |  | c |\n|---|---|---|\n| r1c0 | r1c1 | r1c2 |"


def test_a_pipe_inside_a_cell_is_escaped_and_a_nested_table_is_flattened(tmp_path) -> None:
    document = docx.Document()
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "a|b"
    inner = table.cell(0, 1).add_table(rows=1, cols=2)
    inner.cell(0, 0).text = "inner1"
    inner.cell(0, 1).text = "inner2"
    text = text_of(DocxParser(), save(tmp_path, document))
    assert "a\\|b" in text and "inner1 inner2" in text
    assert separators(text) == 1  # one table, not two


def test_text_in_a_text_box_is_read_once_not_again_from_its_fallback(tmp_path) -> None:
    document = docx.Document()
    paragraph = document.add_paragraph("Body. ")
    alternate = etree.SubElement(paragraph._p, f"{{{MC}}}AlternateContent")
    for branch in ("Choice", "Fallback"):
        holder = etree.SubElement(alternate, f"{{{MC}}}{branch}")
        etree.SubElement(etree.SubElement(holder, f"{{{W}}}r"), f"{{{W}}}t").text = "BOX-TEXT"
    assert text_of(DocxParser(), save(tmp_path, document)).count("BOX-TEXT") == 1


def test_text_inside_a_content_control_is_read(tmp_path) -> None:
    document = docx.Document()
    document.add_paragraph("Before.")
    control = etree.Element(f"{{{W}}}sdt")
    content = etree.SubElement(control, f"{{{W}}}sdtContent")
    etree.SubElement(
        etree.SubElement(etree.SubElement(content, f"{{{W}}}p"), f"{{{W}}}r"), f"{{{W}}}t"
    ).text = "In a control."
    document.element.body.insert(1, control)
    assert text_of(DocxParser(), save(tmp_path, document)) == "Before.\n\nIn a control."


def test_headers_and_footers_are_left_out_of_the_text_but_kept_as_left_out(tmp_path) -> None:
    document = docx.Document()
    document.add_paragraph("Body text only.")
    document.sections[0].header.paragraphs[0].text = "HEADER-TEXT"
    document.sections[0].footer.paragraphs[0].text = "FOOTER-TEXT"
    page = DocxParser().parse(save(tmp_path, document)).pages[0]
    assert page.text == "Body text only."
    assert page.left_out == "HEADER-TEXT\nFOOTER-TEXT"


def test_a_document_of_only_pictures_says_so(tmp_path) -> None:
    document = docx.Document()
    document.add_picture(picture())
    document.add_picture(picture())
    with pytest.raises(ExtractionError, match="only has 2 pictures"):
        DocxParser().parse(save(tmp_path, document))


def test_pictures_next_to_text_are_ignored_and_the_text_is_kept(tmp_path) -> None:
    document = docx.Document()
    document.add_paragraph("Words before.")
    document.add_picture(picture())
    document.add_paragraph("Words after.")
    assert text_of(DocxParser(), save(tmp_path, document)) == "Words before.\n\nWords after."


def test_an_empty_docx_is_refused(tmp_path) -> None:
    with pytest.raises(ExtractionError, match="no extractable text"):
        DocxParser().parse(save(tmp_path, docx.Document()))


def test_a_file_that_is_not_a_docx_is_refused_without_echoing_it(tmp_path) -> None:
    path = write(tmp_path, "a.docx", b"SECRET-BYTES this is not a zip file")
    with pytest.raises(ExtractionError, match="cannot open DOCX") as info:
        DocxParser().parse(path)
    assert "SECRET" not in str(info.value)


def test_a_zip_that_is_not_a_word_document_is_refused(tmp_path) -> None:
    path = tmp_path / "a.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", "SECRET-CONTENT")
    with pytest.raises(ExtractionError, match="cannot read the DOCX") as info:
        DocxParser().parse(path)
    assert "SECRET" not in str(info.value)


def test_a_docx_that_expands_to_too_much_is_refused_before_it_is_read(
    tmp_path, monkeypatch
) -> None:
    document = docx.Document()
    document.add_paragraph("Some body text.")
    path = save(tmp_path, document)
    monkeypatch.setattr(formats, "MAX_DOCX_UNCOMPRESSED_BYTES", 1000)
    with pytest.raises(ExtractionError, match="too much data"):
        DocxParser().parse(path)
    monkeypatch.setattr(formats, "MAX_DOCX_UNCOMPRESSED_BYTES", 10**9)
    monkeypatch.setattr(formats, "MAX_DOCX_ENTRIES", 2)
    with pytest.raises(ExtractionError, match="too much data"):
        DocxParser().parse(path)


def test_an_external_entity_in_a_docx_is_not_expanded(tmp_path) -> None:
    secret = write(tmp_path, "outside.txt", "SECRET-FILE-CONTENT")
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("PLACEHOLDER")
    document.save(buffer)
    path = tmp_path / "xxe.docx"
    with (
        zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as source,
        zipfile.ZipFile(path, "w") as out,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "word/document.xml":
                head, rest = data.decode("utf-8").split("?>", 1)
                doctype = f'<!DOCTYPE d [<!ENTITY xxe SYSTEM "file:///{secret.as_posix()}">]>'
                data = (
                    head + "?>" + doctype + rest.replace("PLACEHOLDER", "before &xxe; after")
                ).encode()
            out.writestr(item, data)
    try:
        text = text_of(DocxParser(), path)
    except ExtractionError:
        return  # refusing the file is also safe
    assert "SECRET-FILE-CONTENT" not in text and "before" in text


def test_docx_reading_never_uses_the_network(tmp_path, no_network) -> None:
    document = docx.Document()
    document.add_paragraph("A link to the web.")
    assert "link" in text_of(DocxParser(), save(tmp_path, document))


def test_a_docx_gives_sections_and_one_page_to_the_chunker(tmp_path) -> None:
    document = docx.Document()
    document.add_heading("Report", level=1)
    document.add_paragraph("Intro words here.")
    document.add_heading("Results", level=2)
    document.add_paragraph("Finding words here.")
    read = read_document(DocxParser(), save(tmp_path, document))
    chunks = chunk_structured([(1, read.pages[0].text)], WordEncoder())
    assert [c.section for c in chunks] == [("Report",), ("Report", "Results")]
    assert all(c.pages == (1,) for c in chunks)
    assert read.report.pages_without_text == 0


# --- CSV -------------------------------------------------------------------------------------

TABLE = "name,count\n" + "".join(f"item{n},{n}\n" for n in range(1, 101))


def csv_chunks(tmp_path: Path, content: str | bytes, cap: int = 40, name: str = "data.csv"):
    parser = CsvParser()
    read = read_document(parser, write(tmp_path, name, content))
    return chunk_csv([(p.page, p.text) for p in read.pages], WordEncoder(), parser.layout, cap)


def test_a_csv_is_read_by_the_csv_reader_and_cut_by_rows() -> None:
    reader = reader_for(Path("a.CSV"))
    assert reader.source_format == "csv" and isinstance(reader.parser, CsvParser)
    assert (
        reader.parser.paginated is False
        and f"reader {formats.READER_VERSION}" in reader.parser.name
    )
    assert reader.chunker == reader.parser.chunk


def test_a_csv_is_chunked_by_whole_rows_with_the_header_on_top_of_every_chunk(tmp_path) -> None:
    chunks = csv_chunks(tmp_path, TABLE)
    assert len(chunks) > 1
    assert all(c.text.split("\n")[0] == "name | count" for c in chunks)
    assert all(c.token_count <= 40 and c.pages == (1,) for c in chunks)
    rows = [line for c in chunks for line in c.text.split("\n")[1:]]
    assert rows == [f"item{n} | {n}" for n in range(1, 101)]  # every row once, whole, in order
    # Each chunk's range names exactly the file rows it holds (the header is row 1).
    first = 2
    for c in chunks:
        last = first + len(c.text.split("\n")) - 2
        assert c.section == ((f"rows {first}-{last}" if last > first else f"row {first}"),)
        first = last + 1
    assert first == 102
    # Packed as full as the limit allows: no chunk could also have taken the next one's first row,
    # counted as the chunker counts (each line break one token; the fake tokenizer gives them none).
    for chunk, following in zip(chunks, chunks[1:], strict=False):
        lines = len(chunk.text.split("\n"))
        next_row = following.text.split("\n")[1]
        assert chunk.token_count + lines + len(next_row.split()) + 1 > 40


def test_a_csv_is_cited_by_its_file_name_and_row_range(tmp_path) -> None:
    path = write(tmp_path, "3f2a.csv", TABLE)  # the saved name; the visitor's name is the document
    prepared = prepare_document(CorpusDocument("w", "prices 2026.csv", path), WordEncoder())
    assert prepared.source_format == "csv" and prepared.error is None
    assert prepared.chunks[0].section[0] == "prices 2026.csv"
    assert prepared.chunks[0].section[1].startswith("rows 2-")


def test_a_csv_with_no_header_repeats_nothing_and_counts_from_row_1(tmp_path) -> None:
    content = "".join(f"{n},{n * 2}\n" for n in range(1, 61))
    chunks = csv_chunks(tmp_path, content, cap=30)
    assert chunks[0].section == ("rows 1-" + str(len(chunks[0].text.split("\n"))),)
    lines = [line for c in chunks for line in c.text.split("\n")]
    assert lines == [f"{n} | {n * 2}" for n in range(1, 61)]  # no line repeated


def test_a_single_row_is_not_taken_as_a_header(tmp_path) -> None:
    chunks = csv_chunks(tmp_path, "only,one,row\n")
    assert [(c.text, c.section) for c in chunks] == [("only | one | row", ("row 1",))]


def test_a_row_longer_than_a_chunk_is_cut_into_parts_each_under_the_header(tmp_path) -> None:
    long_cell = " ".join(f"w{i}" for i in range(100))
    content = f"name,notes\nfirst,short\nsecond,{long_cell}\nthird,short\n"
    chunks = csv_chunks(tmp_path, content, cap=30)
    sections = [c.section[0] for c in chunks]
    parts = [s for s in sections if s.startswith("row 3, part")]
    assert len(parts) >= 4 and parts[0] == f"row 3, part 1 of {len(parts)}"
    assert sections[0] == "row 2" and sections[-1] == "row 4"  # the neighbours stay whole
    assert all(c.text.startswith("name | notes") and c.token_count <= 30 for c in chunks)


def test_a_header_longer_than_half_a_chunk_is_not_repeated(tmp_path) -> None:
    header = ",".join(f"column{i}" for i in range(12))  # 23 tokens: over half of 40, under 40
    content = header + "\n" + "".join(",".join(["1"] * 12) + "\n" for _ in range(8))
    chunks = csv_chunks(tmp_path, content, cap=40)
    assert len(chunks) > 1
    starts = [c.text.split("\n")[0] for c in chunks]
    assert starts.count(csv_line(header.split(","))) == 1
    assert chunks[0].section == ("row 1",)  # the header is then row 1, here a chunk of its own


@pytest.mark.parametrize(
    ("first_row", "header"),
    [
        ("name,count", True),
        ("red,green", True),  # an all-text first row is taken as a header: a guess, stated
        ("item1,12", False),  # a number
        ("2026-01-05,closed", False),  # a date
        ("$1.20,ok", False),  # an amount
        ("name,", False),  # an empty cell
    ],
)
def test_the_first_row_is_a_header_when_filled_and_without_numbers(first_row, header) -> None:
    assert csv_has_header(first_row.split(",")) is header


def test_cells_become_one_line_with_pipes_escaped_and_blank_rows_counted(tmp_path) -> None:
    content = 'name,notes\n\nalpha,"two\nlines"\nbeta,"a | b"\n'
    chunks = csv_chunks(tmp_path, content)
    assert chunks[0].text == "name | notes\nalpha | two lines\nbeta | a \\| b"
    assert chunks[0].section == ("rows 3-4",)  # the blank row 2 counts, as in a spreadsheet


def test_invisible_characters_are_stripped_from_a_csv_as_from_every_format(tmp_path) -> None:
    chunks = csv_chunks(tmp_path, "name,count\nal​pha‮,1\nbeta,2\n")
    assert "alpha | 1" in chunks[0].text and "​" not in chunks[0].text


@pytest.mark.parametrize(
    "content",
    ['name,notes\nalpha,"broken"quote\n', 'a,"never closed\n', b"\x00\x01binary,data"],
)
def test_a_file_named_csv_that_does_not_parse_is_refused(tmp_path, content) -> None:
    with pytest.raises(ExtractionError):
        CsvParser().parse(write(tmp_path, "bad.csv", content))


def test_a_csv_of_only_blank_rows_is_refused(tmp_path) -> None:
    with pytest.raises(ExtractionError, match="no extractable text"):
        csv_rows("\n,\n , \n")


def test_the_csv_chunker_counts_rows_on_its_own_if_the_layout_does_not_fit() -> None:
    chunks = chunk_csv([(1, "a | b\nc | d")], WordEncoder(), CsvLayout(header=False, rows=(9,)))
    assert chunks[0].section == ("rows 1-2",)
