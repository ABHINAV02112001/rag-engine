import pytest

from eval import bakeoff
from eval.bakeoff import (
    FINANCEBENCH_SOURCE,
    Evidence,
    PageIndex,
    answer_key_pages,
    check_document,
    check_page,
    load_evidence,
    main,
    words,
)
from src.common.types import PageText
from src.ingestion.corpus import CorpusDocument

PAGES = [
    PageText(1, "Annual report. Table of Contents. The company sells shoes and bags."),
    PageText(2, "Consolidated statement of cash flows. Net income 5,363 and depreciation 1,488."),
    PageText(3, "Notes to the statements. Inventories 509. Accounts payable 408."),
    PageText(4, "Table of Contents. Risk factors: supply of leather and rubber may change."),
]
CASH_FLOW = "Consolidated statement of cash flows: net income 5,363, depreciation 1,488"


def index(pages=PAGES) -> PageIndex:
    return PageIndex(pages)


# --- words -----------------------------------------------------------------------------------


def test_words_are_lowercase_letters_and_numbers_without_punctuation_or_markup() -> None:
    assert words("Net income | $5,363 | **(1,488)**\n# Heading_1") == {
        "net", "income", "5", "363", "1", "488", "heading",
    }  # fmt: skip


def test_words_of_nothing_is_nothing() -> None:
    assert words("") == set() and words(" | --- | \n") == set()


# --- the page index --------------------------------------------------------------------------


def test_a_word_on_few_pages_weighs_more_than_a_word_on_many() -> None:
    weights = index().weight
    assert weights["leather"] == 1.0  # on one page only
    assert weights["contents"] == 0.5  # on two pages
    assert weights["leather"] > weights["contents"]


def test_scores_say_how_much_of_the_evidence_is_on_each_page() -> None:
    scores = index().scores(CASH_FLOW)
    assert scores[2] == pytest.approx(1.0)
    assert scores[1] < 0.5 and scores[3] < 0.5 and scores[4] < 0.5


def test_evidence_with_no_words_has_no_scores() -> None:
    assert index().scores("") == {} and index().scores(" | --- | ") == {}


def test_evidence_words_that_are_nowhere_in_the_document_score_zero_everywhere() -> None:
    assert set(index().scores("zebra giraffe 777").values()) == {0.0}


# --- checking one page -----------------------------------------------------------------------


def test_text_on_the_right_page_is_a_match() -> None:
    result = check_page(index(), gold_page=2, reference=CASH_FLOW)
    assert (result.status, result.best_page) == ("match", 2)
    assert result.gold_score == pytest.approx(1.0)


def test_a_parser_that_numbers_pages_one_too_high_is_called_shifted() -> None:
    # The same text, but the parser put a blank cover page first: everything moves down by one.
    shifted = [PageText(1, "")] + [PageText(p.page + 1, p.text) for p in PAGES]
    result = check_page(PageIndex(shifted), gold_page=2, reference=CASH_FLOW)
    assert (result.status, result.best_page) == ("shifted", 3)


def test_text_far_from_the_gold_page_is_elsewhere() -> None:
    result = check_page(index(), gold_page=4, reference=CASH_FLOW)
    assert (result.status, result.best_page) == ("elsewhere", 2)


def test_text_the_parser_lost_is_not_found() -> None:
    lost = [PageText(p.page, "" if p.page == 2 else p.text) for p in PAGES]
    # A stray word such as "of" is still on pages 1 and 4, but it must not make those pages win.
    assert check_page(PageIndex(lost), gold_page=2, reference=CASH_FLOW).status == "not found"
    assert check_page(index(), gold_page=2, reference="zebra giraffe").status == "not found"


def test_a_table_written_as_markdown_still_matches() -> None:
    markdown = [
        PageText(1, "# Annual report\n\nThe company sells shoes and bags."),
        PageText(
            2,
            "## Consolidated statement of cash flows\n\n| Net income | 5,363 |\n"
            "| Depreciation | 1,488 |",
        ),  # fmt: skip
        PageText(3, "Inventories 509. Accounts payable 408."),
    ]
    assert check_page(PageIndex(markdown), 2, CASH_FLOW).status == "match"


def test_when_two_pages_score_the_same_the_gold_page_wins_the_tie() -> None:
    twins = [PageText(1, "alpha beta gamma"), PageText(2, "alpha beta gamma")]
    assert check_page(PageIndex(twins), gold_page=2, reference="alpha beta gamma").status == "match"
    assert check_page(PageIndex(twins), gold_page=1, reference="alpha beta gamma").status == "match"


def test_a_gold_page_the_parser_does_not_have_is_not_a_match() -> None:
    result = check_page(index(), gold_page=9, reference=CASH_FLOW)
    assert result.status == "elsewhere" and result.gold_score == 0.0


# --- checking a document ---------------------------------------------------------------------


def test_a_document_check_counts_statuses_and_page_counts(tmp_path) -> None:
    doc = CorpusDocument("ws", "D1", tmp_path / "d1.pdf")
    evidence = [
        Evidence("ws", "D1", 2, CASH_FLOW),
        Evidence("ws", "D1", 3, "Inventories 509 and accounts payable 408"),
        Evidence("ws", "D1", 1, CASH_FLOW),  # wrong gold page on purpose
        Evidence("ws", "OTHER", 2, CASH_FLOW),  # another document: ignored
        Evidence("other-ws", "D1", 2, CASH_FLOW),  # another workspace: ignored
    ]
    check = check_document(doc, PAGES, pdf_pages=4, evidence=evidence, key_pages={2, 3})
    assert check.evidence == 3 and check.in_answer_key == 2
    assert dict(check.statuses) == {"match": 2, "shifted": 1}
    assert check.page_count_ok
    assert not check_document(doc, PAGES[:3], 4, evidence, set()).page_count_ok


# --- the real answer keys --------------------------------------------------------------------


def test_every_golden_evidence_page_is_a_page_named_in_the_golden_answer_keys() -> None:
    keys = answer_key_pages(["eval-golden"])
    golden = load_evidence(["eval-golden"])
    assert golden  # the golden set has quotes
    assert all(e.page in keys[(e.workspace, e.document)] for e in golden)


@pytest.mark.skipif(not FINANCEBENCH_SOURCE.exists(), reason="FinanceBench source not downloaded")
def test_every_financebench_evidence_page_is_a_page_named_in_our_answer_keys() -> None:
    """Catches the 0-based to 1-based shift being applied wrongly in either place."""
    keys = answer_key_pages(["eval-financebench"])
    evidence = load_evidence(["eval-financebench"])
    assert len(evidence) == 189
    assert all(e.page in keys[(e.workspace, e.document)] for e in evidence)


def test_the_command_refuses_an_unknown_document(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["pages", "--parser", "pypdf", "--documents", "NO_SUCH_DOCUMENT"]) == 2
    assert "unknown document: NO_SUCH_DOCUMENT" in capsys.readouterr().out


def test_every_parser_the_command_offers_can_be_built() -> None:
    assert set(bakeoff.PARSERS) == {"pypdf", "docling", "pymupdf4llm"}
