"""Tests for the two parsers that exist only for the parser bake-off (in
eval/experiments/bakeoff_parsers.py).

They need the "bakeoff" dependency group, and Docling's tests also its downloaded models; the
tests that cannot run without them skip with a clear reason.
"""

from pathlib import Path

import pytest

from eval.experiments.bakeoff_parsers import DOCLING_MODELS_DIR, DoclingParser, PyMuPDF4LLMParser
from src.ingestion.parsers import ScannedPdfError, has_no_text, read_document
from src.ingestion.pdf_text import ExtractionError
from tests.conftest import needs_package
from tests.pdf_fixtures import write_encrypted_pdf, write_pdf

TEXT = "A page with plenty of ordinary visible text on it."  # well over 20 visible characters


# --- PyMuPDF4LLM (needs the "bakeoff" dependency group) -------------------------------------


@pytest.fixture
def pymupdf4llm_parser() -> PyMuPDF4LLMParser:
    needs_package("pymupdf4llm")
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
    needs_package("docling")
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
    needs_package("docling")
    if not DOCLING_MODELS_DIR.exists():
        pytest.skip("needs Docling's models, which are not downloaded")
    return DoclingParser()


def make_image_only_pdf(path: Path, pages: int) -> Path:
    """A PDF whose pages are pictures of big words and have NO text layer: a scan."""
    needs_package("PIL")
    from PIL import Image as image_module
    from PIL import ImageDraw as draw_module
    from PIL import ImageFont as font_module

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
