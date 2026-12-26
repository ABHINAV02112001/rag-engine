import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.common.types import PageText, ParsedDocument
from src.ingestion.parsers import (
    CLEANING_FLAG_SHARE,
    MIN_VISIBLE_CHARACTERS,
    ScannedPdfError,
    TextReport,
    has_no_text,
    read_document,
)
from src.ingestion.pdf_text import PypdfParser
from tests.conftest import needs_package
from tests.pdf_fixtures import write_pdf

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


# --- the runtime package does not use the bake-off libraries --------------------------------------
#
# PyMuPDF4LLM is AGPL-3.0 and Docling is heavy (it pulls in torch). Both are used only by the
# parser bake-off, in eval/experiments/bakeoff_parsers.py. Nothing under src/ may import them, not
# even lazily inside a function, and importing the runtime must not load them.
#
# The same goes for the ideas that were measured and dropped (eval/experiments/), and for the
# evaluation as a whole: the app must not depend on code that is not part of it.

REPO_ROOT = Path(__file__).resolve().parents[1]
BAKEOFF_LIBRARIES = {
    "pymupdf",
    "fitz",
    "pymupdf4llm",
    "docling",
    "docling_core",
    "docling_parse",
    "docling_ibm_models",
    "torch",
    "torchvision",
}


def imported_top_level_names(path: Path) -> list[tuple[int, str]]:
    """Every module a file imports, wherever the import is (also inside functions)."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def test_no_file_under_src_imports_a_bake_off_library() -> None:
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {name}"
        for path in sorted((REPO_ROOT / "src").rglob("*.py"))
        for line, name in imported_top_level_names(path)
        if name in BAKEOFF_LIBRARIES
    ]
    assert offenders == []


def test_nothing_under_src_imports_the_dropped_experiments_or_the_evaluation() -> None:
    dropped = {path.stem for path in (REPO_ROOT / "eval" / "experiments").glob("*.py")}
    assert {"hybrid", "rerank", "verify", "route", "parent_child", "bakeoff_parsers"} <= dropped
    offenders = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        where = path.relative_to(REPO_ROOT)
        offenders += [
            f"{where}:{line} imports {name}"
            for line, name in imported_top_level_names(path)
            if name == "eval"
        ]
        # An import by name (importlib.import_module) would not be seen above.
        offenders += [f"{where} names eval.experiments"] * ("eval.experiments" in source)
    assert offenders == []
    # And in fact: starting the app loads no module of the evaluation.
    loaded = "print([m for m in sys.modules if m.split('.')[0] == 'eval'])"
    code = f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import src.api.app; {loaded}"
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert done.stdout.strip() == "[]", done.stderr[-500:]


def test_no_source_file_under_src_names_the_agpl_library() -> None:
    mentions = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted((REPO_ROOT / "src").rglob("*.py"))
        if "pymupdf" in path.read_text(encoding="utf-8").lower()
    ]
    assert mentions == []


def loaded_after(code: str) -> set[str]:
    """Run ``code`` in a fresh Python and return which bake-off libraries ended up loaded."""
    script = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        f"{code}\n"
        f"names = {sorted(BAKEOFF_LIBRARIES)!r}\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules} & set(names))))\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-500:]
    return set(json.loads(done.stdout.strip().splitlines()[-1]))


def test_importing_every_module_of_the_runtime_loads_no_bake_off_library() -> None:
    code = (
        "import importlib, pkgutil, src\n"
        "for m in pkgutil.walk_packages(src.__path__, 'src.'):\n"
        "    importlib.import_module(m.name)\n"
    )
    assert loaded_after(code) == set()


def test_importing_the_bake_off_code_itself_does_not_load_them_either() -> None:
    # The libraries are imported only when a bake-off parser actually runs.
    assert loaded_after("import eval.bakeoff, eval.experiments.bakeoff_parsers") == set()


def test_the_evaluation_command_loads_no_heavy_library_until_a_rerank_run_asks_for_it() -> None:
    # A plain `uv sync` installs no torch, so importing eval.run (which knows about the reranker)
    # must not need it.
    assert loaded_after("import eval.run, eval.experiments.rerank") == set()


def test_the_isolation_check_does_notice_a_bake_off_library_when_one_is_loaded() -> None:
    needs_package("pymupdf")  # only meaningful where the bake-off libraries are installed
    assert loaded_after("import pymupdf") == {"pymupdf"}
