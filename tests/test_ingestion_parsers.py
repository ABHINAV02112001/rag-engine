from pathlib import Path

import pytest

from src.common.types import PageText, ParsedDocument
from src.ingestion.parsers import (
    CLEANING_FLAG_SHARE,
    DOCLING_MODELS_DIR,
    MIN_VISIBLE_CHARACTERS,
    DoclingParser,
    PyMuPDF4LLMParser,
    ScannedPdfError,
    TextReport,
    has_no_text,
    read_document,
)
from src.ingestion.pdf_text import ExtractionError, PypdfParser
from tests.pdf_fixtures import write_encrypted_pdf, write_pdf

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


def test_text_a_parser_left_out_on_purpose_is_kept_and_cleaned_but_not_counted() -> None:
    parser = FakeParser([TEXT, TEXT])
    parser.result = ParsedDocument(
        pages=[
            PageText(page=1, text=TEXT, left_out="Header\x00 text"),
            PageText(page=2, text=TEXT),
        ]
    )
    result = read_document(parser, Path("unused.pdf"))
    assert [p.left_out for p in result.pages] == ["Header text", ""]  # NULs removed too
    assert result.report.characters_parsed == 2 * len(TEXT)  # left-out text is not in the counts
    assert result.report.characters_removed == 0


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


# --- PyMuPDF4LLM (needs the "bakeoff" dependency group) -------------------------------------


@pytest.fixture
def pymupdf4llm_parser() -> PyMuPDF4LLMParser:
    pytest.importorskip("pymupdf4llm")
    return PyMuPDF4LLMParser()


def test_pymupdf4llm_returns_one_text_per_page_with_one_based_numbers(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    path = write_pdf(tmp_path / "a.pdf", [TEXT, "", "Third page with plain text here."])
    result = pymupdf4llm_parser.parse(path)
    assert [p.page for p in result.pages] == [1, 2, 3]
    assert TEXT in result.pages[0].text and "Third page" in result.pages[2].text
    assert result.pages[1].text.strip() == "" and not result.encrypted


def test_pymupdf4llm_pages_work_with_the_shared_checks(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    path = write_pdf(tmp_path / "a.pdf", [TEXT, "", TEXT])
    report_ = read_document(pymupdf4llm_parser, path).report
    assert (report_.page_count, report_.pages_without_text) == (3, 1)


def test_pymupdf4llm_rejects_a_scanned_pdf_through_the_shared_check(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    path = write_pdf(tmp_path / "blank.pdf", ["", "", ""])
    with pytest.raises(ScannedPdfError):
        read_document(pymupdf4llm_parser, path)


def test_pymupdf4llm_opens_an_encrypted_pdf_with_an_empty_password(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    result = pymupdf4llm_parser.parse(write_encrypted_pdf(tmp_path / "enc.pdf", [TEXT]))
    assert result.encrypted and TEXT in result.pages[0].text


def test_pymupdf4llm_needs_a_password_without_leaking_text(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    path = write_encrypted_pdf(tmp_path / "locked.pdf", [TEXT], user_password="needed-pw")
    with pytest.raises(ExtractionError) as info:
        pymupdf4llm_parser.parse(path)
    assert TEXT not in str(info.value) and "needed-pw" not in str(info.value)


def test_pymupdf4llm_rejects_a_file_that_is_not_a_pdf(
    tmp_path: Path, pymupdf4llm_parser: PyMuPDF4LLMParser
) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(ExtractionError):
        pymupdf4llm_parser.parse(path)


def test_pymupdf4llm_name_has_both_versions(pymupdf4llm_parser: PyMuPDF4LLMParser) -> None:
    name = pymupdf4llm_parser.name
    assert name.startswith("pymupdf4llm 0.2.4 (pymupdf 1.26.7)") or "(pymupdf " in name


# --- Docling (needs the "bakeoff" group and its downloaded models) ---------------------------


def test_docling_runs_with_ocr_off_and_the_table_model_on() -> None:
    pytest.importorskip("docling")
    options = DoclingParser().pipeline_options()
    assert options.do_ocr is False  # Docling's own default is True
    assert options.do_table_structure is True
    assert str(options.table_structure_options.mode.value) == "accurate"
    assert options.artifacts_path == DOCLING_MODELS_DIR


def test_docling_name_carries_the_version_and_the_settings() -> None:
    name = DoclingParser().name
    assert name.startswith("docling ") and name.endswith("ocr=off tables=accurate")
    assert DoclingParser(table_mode="fast").name.endswith("ocr=off tables=fast")


def test_docling_parser_can_be_sent_to_a_worker_process() -> None:
    import pickle

    parser = DoclingParser()
    parser._converter = object()  # as if the models were already loaded
    copy = pickle.loads(pickle.dumps(parser))
    assert copy._converter is None and copy.name == parser.name


@pytest.fixture(scope="module")
def docling_parser() -> DoclingParser:
    """One parser for all real-Docling tests: loading its models takes about ten seconds."""
    pytest.importorskip("docling")
    if not DOCLING_MODELS_DIR.exists():
        pytest.skip("Docling's models are not downloaded")
    return DoclingParser()


def make_image_only_pdf(path: Path, pages: int) -> Path:
    """A PDF whose pages are pictures of big words and have NO text layer: a scan."""
    image_module = pytest.importorskip("PIL.Image")
    font_module = pytest.importorskip("PIL.ImageFont")
    draw_module = pytest.importorskip("PIL.ImageDraw")
    images = []
    for _ in range(pages):
        image = image_module.new("RGB", (1000, 400), "white")
        draw = draw_module.Draw(image)
        draw.text(
            (40, 120),
            "REVENUE WAS 4821 MILLION",
            fill="black",
            font=font_module.load_default(size=56),
        )
        images.append(image)
    images[0].save(path, "PDF", save_all=True, append_images=images[1:])
    return path


def test_docling_reads_a_text_pdf_page_by_page(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    path = write_pdf(tmp_path / "a.pdf", [TEXT, "", "Third page with plain text here."])
    result = docling_parser.parse(path)
    assert [p.page for p in result.pages] == [1, 2, 3]
    assert "ordinary visible text" in result.pages[0].text
    assert "Third page" in result.pages[2].text
    assert has_no_text(result.pages[1].text)


def test_docling_gives_every_page_a_left_out_text_and_can_warm_up(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    docling_parser.warm_up()  # loads the models; a second call changes nothing
    result = docling_parser.parse(write_pdf(tmp_path / "a.pdf", [TEXT, "", TEXT]))
    assert all(isinstance(p.left_out, str) for p in result.pages)
    assert TEXT not in result.pages[0].left_out  # body text is not "left out"


def test_docling_does_not_ocr_a_picture_of_text(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    """The proof that OCR is off: the words are in the picture, and none of them come out."""
    path = make_image_only_pdf(tmp_path / "scan.pdf", pages=1)
    text = docling_parser.parse(path).pages[0].text
    assert "REVENUE" not in text.upper() and "4821" not in text
    assert has_no_text(text)  # also no "<!-- image -->" marker or other filler


def test_a_scanned_pdf_is_rejected_after_docling_with_the_clear_message(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    path = make_image_only_pdf(tmp_path / "scan.pdf", pages=2)
    with pytest.raises(ScannedPdfError, match=r"looks scanned: 2 of 2 pages have no text layer"):
        read_document(docling_parser, path)


def test_docling_rejects_a_file_that_is_not_a_pdf(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"this is not a pdf, and it has a SECRET in it")
    with pytest.raises(ExtractionError) as info:
        docling_parser.parse(path)
    assert "SECRET" not in str(info.value)


def test_docling_in_small_batches_gives_the_same_pages_as_all_at_once(
    tmp_path: Path, docling_parser: DoclingParser
) -> None:
    pages = [f"Page {n} has its own ordinary visible text number {n * 7}." for n in range(1, 6)]
    path = write_pdf(tmp_path / "five.pdf", pages)
    original = docling_parser.batch_pages
    try:
        docling_parser.batch_pages = None
        whole = docling_parser.parse(path)
        docling_parser.batch_pages = 2  # batches of 2, 2 and 1 page
        batched = docling_parser.parse(path)
    finally:
        docling_parser.batch_pages = original
    assert [p.page for p in batched.pages] == [1, 2, 3, 4, 5]
    assert batched == whole  # every page: text, left-out text and error


# --- readers of formats without pages -------------------------------------------------------


class NoPagesParser(FakeParser):
    paginated = False


def test_a_short_note_from_a_format_without_pages_is_not_called_scanned() -> None:
    parser = NoPagesParser(["Short note."])  # 10 visible characters: under the page minimum
    result = read_document(parser, Path("note.md"))
    assert result.report.pages_without_text == 0 and result.pages[0].text == "Short note."


def test_the_same_short_text_from_a_paged_parser_is_still_called_scanned() -> None:
    with pytest.raises(ScannedPdfError):
        read_document(FakeParser(["Short note."]), Path("note.pdf"))
