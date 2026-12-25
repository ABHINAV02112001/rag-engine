import time
from pathlib import Path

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
from eval.experiments.bakeoff_parsers import DoclingParser
from src.common.types import PageText
from src.ingestion.corpus import CorpusDocument
from src.ingestion.pdf_text import ExtractionError
from tests.test_ingestion_chunking import WordEncoder, table
from tests.test_ingestion_chunking import words as numbered_words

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


# --- the dry run -----------------------------------------------------------------------------


def test_every_bakeoff_document_is_in_the_corpus_and_has_questions() -> None:
    from eval.bakeoff import BAKEOFF_DOCUMENTS, question_counts
    from src.ingestion.corpus import load_corpus

    assert len(BAKEOFF_DOCUMENTS) == len(set(BAKEOFF_DOCUMENTS))  # no document twice
    assert 10 <= len(BAKEOFF_DOCUMENTS) <= 20  # the roadmap's range
    assert set(BAKEOFF_DOCUMENTS) <= {d.document for d in load_corpus()}
    counts = question_counts(BAKEOFF_DOCUMENTS)
    assert all(answerable + unanswerable >= 1 for answerable, unanswerable in counts.values())


def test_question_counts_split_answerable_from_unanswerable() -> None:
    from eval.bakeoff import question_counts

    # The golden set has 8 unanswerable questions: 3 on NIST, 3 on the Fed report, 2 on the paper.
    counts = question_counts(["nist-ai-rmf-1-0", "fed-mpr-2026-07", "lost-in-the-middle"])
    assert counts == {
        "nist-ai-rmf-1-0": (13, 3),
        "fed-mpr-2026-07": (13, 3),
        "lost-in-the-middle": (13, 2),
    }


def test_a_document_without_questions_counts_zero() -> None:
    from eval.bakeoff import question_counts

    assert question_counts(["NOT_A_DOCUMENT"]) == {"NOT_A_DOCUMENT": (0, 0)}


def test_token_ratio_is_total_over_total_and_falls_back_when_nothing_is_measured() -> None:
    from eval.bakeoff import UNMEASURED_TOKEN_RATIO, token_ratio

    assert token_ratio([(120, 100), (300, 200)]) == pytest.approx(420 / 300)
    assert token_ratio([]) == UNMEASURED_TOKEN_RATIO
    assert token_ratio([], default=2.0) == 2.0


def test_seconds_per_page_gives_overall_fastest_and_slowest() -> None:
    from eval.bakeoff import seconds_per_page

    overall, fastest, slowest = seconds_per_page([(10.0, 5), (90.0, 10), (0.0, 0)]) or (0, 0, 0)
    assert overall == pytest.approx(100 / 15)  # a document with no pages is ignored
    assert (fastest, slowest) == (2.0, 9.0)
    assert seconds_per_page([]) is None and seconds_per_page([(5.0, 0)]) is None


def test_chunk_token_total_counts_the_tokens_the_chunks_would_cost() -> None:
    from eval.bakeoff import chunk_token_total
    from tests.test_ingestion_chunking import WordEncoder
    from tests.test_ingestion_chunking import words as numbered_words

    pages = [PageText(1, numbered_words(0, 500)), PageText(2, numbered_words(500, 500))]
    # 1000 tokens: windows of 800 starting at 0 and 700 -> 800 + 300 tokens
    assert chunk_token_total(pages, WordEncoder()) == 1100  # type: ignore[arg-type]


# --- the run: scoring, timing and text comparison --------------------------------------------


def test_numeric_share_is_the_share_of_words_that_are_numbers() -> None:
    from eval.bakeoff import numeric_share

    assert numeric_share("Net income $5,363 (1,488) 12.5% and more") == pytest.approx(3 / 7)
    assert numeric_share("only words here") == 0.0
    assert numeric_share("") == 0.0


def test_golden_table_lookup_questions_are_table_questions() -> None:
    from eval.bakeoff import table_question_ids
    from eval.datasets import load_dataset

    golden = load_dataset("golden")
    ids = table_question_ids(golden)
    assert {q.id for q in golden if q.type == "table_lookup"} <= ids
    assert all(q.type == "table_lookup" for q in golden if q.id in ids)  # golden: by type only


def test_each_parser_has_its_own_workspace_per_dataset() -> None:
    from eval.bakeoff import workspace_name

    assert workspace_name("docling", "golden") == "bakeoff-docling-golden"
    assert workspace_name("pypdf", "financebench") == "bakeoff-pypdf-financebench"


@pytest.mark.parametrize(
    ("mean", "peak", "expected"),
    [
        (0.5, 3.0, False),
        (5.0, 30.0, False),
        (5.1, 3.0, True),
        (0.5, 30.1, True),
        (None, None, None),
    ],
)
def test_a_parse_is_disturbed_only_when_other_programs_used_the_computer(
    mean, peak, expected
) -> None:
    from eval.bakeoff import is_disturbed

    assert is_disturbed(mean, peak) is expected


def test_the_cpu_monitor_takes_samples_while_it_runs() -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import CpuMonitor

    with CpuMonitor(interval=0.05) as monitor:
        time.sleep(0.4)
    assert len(monitor.samples) >= 3
    assert all(0.0 <= s <= 100.0 for s in monitor.samples)
    assert monitor.peak >= monitor.mean >= 0.0


def test_a_monitor_with_no_samples_reports_nothing() -> None:
    from eval.bakeoff import CpuMonitor

    assert CpuMonitor().mean is None and CpuMonitor().peak is None


def row(id, dataset, table, recall, rr):
    return {
        "id": id,
        "dataset": dataset,
        "document": "D",
        "type": "t",
        "table": table,
        "recall": recall,
        "rr": rr,
    }


ROWS = [
    row("g1", "golden", True, 1.0, 1.0),
    row("g2", "golden", False, 0.5, 0.5),
    row("f1", "financebench", True, 0.0, 0.0),
    row("f2", "financebench", False, 1.0, 0.25),
]


def test_scores_are_summarised_per_group_of_questions() -> None:
    from eval.bakeoff import summarize_rows

    result = summarize_rows(ROWS)
    assert result["all"] == {"n": 4, "recall": 0.625, "mrr": 0.4375, "hits": 3}
    assert (result["golden"]["n"], result["golden"]["recall"]) == (2, 0.75)
    assert (result["financebench"]["n"], result["financebench"]["hits"]) == (2, 1)
    assert (result["table"]["n"], result["table"]["recall"]) == (2, 0.5)
    assert (result["text"]["n"], result["text"]["mrr"]) == (2, 0.375)


def test_an_empty_group_has_no_scores() -> None:
    from eval.bakeoff import summarize_rows

    assert summarize_rows([])["all"] == {"n": 0, "recall": None, "mrr": None, "hits": 0}


def test_two_parsers_are_compared_question_by_question() -> None:
    from eval.bakeoff import compare_rows

    other = [
        row("g1", "golden", True, 0.5, 0.5),
        row("g2", "golden", False, 0.5, 0.5),
        row("f1", "financebench", True, 1.0, 1.0),
        row("f2", "financebench", False, 1.0, 0.25),
    ]
    assert compare_rows(ROWS, other) == {"a_better": 1, "b_better": 1, "same": 2}
    assert compare_rows(ROWS, ROWS[:2]) == {"a_better": 0, "b_better": 0, "same": 2}


def test_time_stats_give_overall_mean_spread_and_disturbance_counts() -> None:
    from eval.bakeoff import time_stats

    entries = [
        {"seconds": 10.0, "pages": 5, "other_cpu_mean": 0.5, "other_cpu_peak": 4.0},
        {"seconds": 90.0, "pages": 10, "other_cpu_mean": 9.0, "other_cpu_peak": 40.0},
        {"seconds": 6.0, "pages": 3, "other_cpu_mean": None, "other_cpu_peak": None},
        {"seconds": 1.0, "pages": 0, "other_cpu_mean": 0.0, "other_cpu_peak": 0.0},
    ]
    stats = time_stats(entries)
    assert (stats["documents"], stats["pages"], stats["seconds"]) == (3, 18, 106.0)
    assert stats["overall"] == pytest.approx(106 / 18)
    assert stats["mean_of_documents"] == pytest.approx((2 + 9 + 2) / 3)
    assert (stats["fastest"], stats["slowest"]) == (2.0, 9.0)
    assert (stats["disturbed"], stats["unmeasured"], stats["worst_other_cpu"]) == (1, 1, 40.0)
    assert time_stats([])["overall"] is None


def test_characters_a_parser_lacks_count_words_the_other_has_and_it_does_not() -> None:
    from eval.bakeoff import characters, lacks, word_counts

    reference = word_counts("net income 5,363 and net income 1,488")
    mine = word_counts("net income 5,363")
    # missing: "net" and "income" once each (3 + 6), "and" (3), "1" and "488" (1 + 3)
    assert lacks(reference, mine) == 3 + 6 + 3 + 1 + 3
    assert lacks(reference, reference) == 0
    assert characters(word_counts("ab cd cd")) == 6


def test_words_left_out_on_purpose_are_not_counted_as_lost() -> None:
    from eval.bakeoff import lacks, word_counts

    reference = word_counts("table of contents revenue grew")
    mine = word_counts("revenue grew")
    header = word_counts("table of contents")
    assert lacks(reference, mine) == 5 + 2 + 8
    assert lacks(reference, mine, excused=header) == 0


def test_the_lack_matrix_goes_both_ways_and_separates_what_was_left_out_on_purpose() -> None:
    from eval.bakeoff import lack_matrix

    texts = {
        "a": {"D": ("alpha beta gamma", "")},
        "b": {"D": ("alpha beta", "gamma")},  # b dropped "gamma" on purpose
        "c": {"D": ("alpha", "")},
    }
    matrix = lack_matrix(texts)
    assert matrix["b"]["a"] == {"lacks": 5, "of": 14, "on_purpose": 5}
    assert matrix["a"]["b"] == {"lacks": 0, "of": 9, "on_purpose": 0}
    assert matrix["c"]["a"] == {"lacks": 9, "of": 14, "on_purpose": 0}
    assert matrix["a"]["c"]["lacks"] == 0
    assert "a" not in matrix["a"]  # no parser is compared with itself


def fake_documents(tmp_path, names):
    docs = []
    for name in names:
        path = tmp_path / f"{name}.pdf"
        path.write_bytes(name.encode())
        docs.append(CorpusDocument("ws", name, path))
    return docs


def test_resuming_a_parse_does_not_parse_finished_documents_again(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import PARSERS, load_timing, parse_phase
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache

    calls: list[str] = []

    class Fake:
        name = "fake 1.0"

        def parse(self, path):
            calls.append(path.name)
            return ParsedDocument(pages=[PageText(1, "text on a page"), PageText(2, "more text")])

    monkeypatch.setitem(PARSERS, "pypdf", Fake)
    monkeypatch.setattr(bakeoff, "TIMING_FILE", tmp_path / "timing.json")
    docs = fake_documents(tmp_path, ["one", "two"])
    cache = ParseCache(tmp_path / "cache")
    messages: list[str] = []

    assert parse_phase("pypdf", docs, cache, messages.append) == []
    assert calls == ["one.pdf", "two.pdf"]
    timing = load_timing()["fake 1.0"]
    assert set(timing) == {"one", "two"} and timing["one"]["pages"] == 2
    assert timing["one"]["other_cpu_mean"] is not None  # measured while parsing

    messages.clear()
    assert parse_phase("pypdf", docs, cache, messages.append) == []
    assert calls == ["one.pdf", "two.pdf"]  # nothing was parsed again
    assert all("already parsed" in m for m in messages)


def test_a_document_that_cannot_be_read_is_reported_and_the_rest_carry_on(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import PARSERS, parse_phase
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache

    class Fake:
        name = "fake 1.0"

        def parse(self, path):
            if path.name == "bad.pdf":
                raise ExtractionError("cannot open PDF: ValueError")
            return ParsedDocument(pages=[PageText(1, "text on a page")])

    monkeypatch.setitem(PARSERS, "pypdf", Fake)
    monkeypatch.setattr(bakeoff, "TIMING_FILE", tmp_path / "timing.json")
    docs = fake_documents(tmp_path, ["bad", "good"])
    assert parse_phase("pypdf", docs, ParseCache(tmp_path / "c"), lambda m: None) == ["bad"]


def test_a_real_run_is_refused_without_yes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run"]) == 2
    assert "would spend money" in capsys.readouterr().out


def test_a_run_needs_the_openai_key(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(bakeoff, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    assert main(["run", "--yes"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_a_bad_cost_cap_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["run", "--yes", "--max-cost-usd", "0"])


def test_the_default_cost_cap_is_fifteen_cents_and_the_slow_parser_runs_last() -> None:
    assert bakeoff.DEFAULT_MAX_COST_USD == 0.15
    assert bakeoff.RUN_ORDER == ("pypdf", "pymupdf4llm", "docling")


# --- the report ------------------------------------------------------------------------------


def fake_results() -> dict:
    def parser(name, recall, seconds):
        rows = [
            row("g1", "golden", True, recall, recall),
            row("g2", "golden", False, recall, recall),
            row("f1", "financebench", True, recall, recall),
            row("f2", "financebench", False, recall, recall),
        ]
        from eval.bakeoff import summarize_rows, time_stats

        entries = [{"seconds": seconds, "pages": 10, "other_cpu_mean": 0.4, "other_cpu_peak": 2.0}]
        return {
            "name": f"{name} 1.0",
            "retrieval": summarize_rows(rows),
            "rows": rows,
            "timing": time_stats(entries),
            "page_check": {
                "documents_with_right_page_count": 15,
                "documents": 15,
                "evidence": 30,
                "match": 28,
                "shifted": 1,
                "elsewhere": 1,
                "not found": 0,
            },
            "cleaning": {"characters_removed": 589, "pages_without_text": 3},
            "failed": [],
        }

    lacks = {
        "pypdf": {"pymupdf4llm": {"lacks": 10, "of": 100, "on_purpose": 0},
                  "docling": {"lacks": 20, "of": 200, "on_purpose": 0}},
        "pymupdf4llm": {"pypdf": {"lacks": 30, "of": 300, "on_purpose": 0},
                        "docling": {"lacks": 40, "of": 200, "on_purpose": 0}},
        "docling": {"pypdf": {"lacks": 50, "of": 500, "on_purpose": 12},
                    "pymupdf4llm": {"lacks": 60, "of": 600, "on_purpose": 6}},
    }  # fmt: skip
    return {
        "created": "2026-11-30T10:00:00+00:00",
        "code": {"commit": "abc1234", "uncommitted_changes": False},
        "documents": ["D1", "D2"],
        "questions": {"total": 5, "answerable": 4, "table": 2},
        "top_k": 5,
        "spent_usd": 0.0512,
        "max_cost_usd": 0.15,
        "parsers": {
            "pypdf": parser("pypdf", 0.5, 20.0),
            "pymupdf4llm": parser("pymupdf4llm", 0.6, 100.0),
            "docling": parser("docling", 0.7, 400.0),
        },
        "lacks": lacks,
        "paired": {"pypdf vs docling": {"a_better": 1, "b_better": 3, "same": 0}},
    }


def test_the_report_states_the_scope_the_noise_and_the_licence() -> None:
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    assert "The scores cover 2 documents and 5 questions (4 with a gold page" in text
    assert "with each other only" in text and "0.503" in text and "not comparable" in text
    assert "Gaps under about 5 points are within noise" in text.replace("**", "")
    assert "AGPL-3.0" in text and "`bakeoff` dependency group" in text


def test_the_report_has_a_row_for_every_parser_in_every_table() -> None:
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    for heading in ("## Retrieval", "## Speed", "## Text one parser lacks", "## Page-number check"):
        assert heading in text
    assert "| pypdf | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |" in text  # recall@5 by group
    assert "| docling | 0.700 |" in text
    assert (
        "All (4) | Golden (2) | FinanceBench (2) | Table questions (2) | Text questions (2)" in text
    )


def test_the_report_shows_the_text_lost_in_both_directions_and_what_was_left_out() -> None:
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    assert "| **docling** lacks | 50 (10.0%) | 60 (10.0%) | - |" in text
    assert "| **pypdf** lacks | - | 10 (10.0%) | 20 (10.0%) |" in text
    assert "left out on purpose" in text and "| docling | pypdf | 12 | 38 |" in text


def test_the_report_gives_speed_and_a_full_corpus_estimate() -> None:
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    assert "| docling | 10 | 400 s | 40.00 |" in text
    # 40 s/page over 12,155 pages is about 135 hours
    assert "| docling | 135.1 h |" in text
    assert "disturbed" in text and "not measured" in text


def test_the_report_shows_the_page_check_and_cleaning_counts() -> None:
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    assert "| pypdf | 15 of 15 | 30 | 28 | 1 | 1 | 0 |" in text
    assert "| pypdf | 589 | 3 |" in text


def test_the_report_is_written_from_the_saved_results(tmp_path, monkeypatch) -> None:
    import json

    results = tmp_path / "results.json"
    results.write_text(json.dumps(fake_results()), encoding="utf-8")
    monkeypatch.setattr(bakeoff, "RESULTS_FILE", results)
    out = tmp_path / "bakeoff.md"
    assert main(["report", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Parser bake-off")


def test_a_report_without_results_says_so(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(bakeoff, "RESULTS_FILE", tmp_path / "missing.json")
    assert main(["report", "--out", str(tmp_path / "x.md")]) == 2
    assert "no results yet" in capsys.readouterr().out


# --- warm-up, the memory guard and re-timing ---------------------------------------------------


def test_the_pypdf_parser_can_warm_up_quietly(capsys: pytest.CaptureFixture[str]) -> None:
    from src.ingestion.pdf_text import PypdfParser

    parser = PypdfParser()
    parser.warm_up()
    parser.warm_up()  # repeating it changes nothing
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_the_pymupdf4llm_parser_warms_up_without_printing_its_advertisement(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    # find_spec does not import the library: importing it here would print the advertisement
    if importlib.util.find_spec("pymupdf4llm") is None:
        pytest.skip("pymupdf4llm is not installed")
    from eval.experiments.bakeoff_parsers import PyMuPDF4LLMParser

    parser = PyMuPDF4LLMParser()
    parser.warm_up()
    parser.warm_up()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_free_memory_is_a_positive_number_of_gb() -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import free_memory_gb

    assert 0 < free_memory_gb() < 100_000


def test_the_guard_stops_the_run_when_free_memory_falls_below_the_limit() -> None:
    from eval.bakeoff import MemoryGuard

    readings = iter([4.0, 3.0, 1.4, 9.0])
    stopped: list[float] = []
    guard = MemoryGuard(minimum_gb=1.5, interval=0.01, read=lambda: next(readings),
                        on_low=stopped.append)  # fmt: skip
    guard.start()
    deadline = time.time() + 5
    while not stopped and time.time() < deadline:
        time.sleep(0.01)
    guard.stop()
    assert stopped == [1.4]  # it reacted to the first reading under the limit, and only once
    assert guard.lowest_gb == 1.4


def test_the_guard_leaves_a_run_alone_while_memory_is_enough() -> None:
    from eval.bakeoff import MemoryGuard

    stopped: list[float] = []
    guard = MemoryGuard(minimum_gb=1.5, interval=0.01, read=lambda: 2.0, on_low=stopped.append)
    guard.start()
    time.sleep(0.1)
    guard.stop()
    assert stopped == [] and guard.lowest_gb == 2.0


def test_stopping_for_memory_prints_where_to_resume_and_exits_with_its_own_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exits: list[int] = []
    monkeypatch.setattr(bakeoff.os, "_exit", exits.append)
    bakeoff.stop_for_memory(1.2)
    out = capsys.readouterr().out
    assert exits == [bakeoff.EXIT_LOW_MEMORY]
    assert "STOPPED: free memory fell to 1.2 GB" in out
    assert "Progress is saved" in out and "without --reset" in out


def test_the_limit_is_one_and_a_half_gb() -> None:
    assert bakeoff.MIN_FREE_MEMORY_GB == 1.5


def test_a_run_that_starts_with_too_little_memory_stops_before_doing_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    from pydantic import SecretStr

    monkeypatch.setattr(
        bakeoff, "get_settings", lambda: SimpleNamespace(openai_api_key=SecretStr("sk-not-real"))
    )
    monkeypatch.setattr(bakeoff, "free_memory_gb", lambda: 1.0)
    assert main(["run", "--yes"]) == 3
    out = capsys.readouterr().out
    assert "free memory at start: 1.0 GB" in out and "not enough free memory" in out


def test_retiming_forgets_only_the_named_parsers(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval.bakeoff import PARSERS, forget_timing, load_timing, save_timing
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache, file_sha256

    class Fake:
        def __init__(self, name):
            self.name = name

    monkeypatch.setitem(PARSERS, "pypdf", lambda: Fake("pypdf 1"))
    monkeypatch.setitem(PARSERS, "docling", lambda: Fake("docling 1"))
    monkeypatch.setattr(bakeoff, "TIMING_FILE", tmp_path / "timing.json")
    docs = fake_documents(tmp_path, ["one"])
    cache = ParseCache(tmp_path / "cache")
    sha = file_sha256(docs[0].path)
    document = ParsedDocument(pages=[PageText(1, "text on a page")])
    for name in ("pypdf 1", "docling 1"):
        cache.put(sha, name, document, seconds=1.0)
    save_timing({"pypdf 1": {"one": {"seconds": 1}}, "docling 1": {"one": {"seconds": 9}}})

    forget_timing(["pypdf"], docs, cache)
    assert cache.get(sha, "pypdf 1") is None and cache.get(sha, "docling 1") is not None
    assert load_timing() == {"docling 1": {"one": {"seconds": 9}}}


def test_an_unknown_parser_cannot_be_retimed() -> None:
    with pytest.raises(SystemExit):
        main(["run", "--yes", "--retime", "nonsense"])


def test_the_library_is_warmed_up_once_before_the_first_document_is_timed(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import PARSERS, load_timing, parse_phase
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache

    events: list[str] = []

    class Fake:
        name = "fake 1.0"

        def warm_up(self):
            events.append("warm up")

        def parse(self, path):
            events.append(f"parse {path.name}")
            return ParsedDocument(pages=[PageText(1, "text on a page")])

    monkeypatch.setitem(PARSERS, "pypdf", Fake)
    monkeypatch.setattr(bakeoff, "TIMING_FILE", tmp_path / "timing.json")
    docs = fake_documents(tmp_path, ["one", "two"])
    cache = ParseCache(tmp_path / "cache")
    messages: list[str] = []

    parse_phase("pypdf", docs, cache, messages.append, free_memory=lambda: 3.14159)
    assert events == ["warm up", "parse one.pdf", "parse two.pdf"]
    assert all("free memory 3.1 GB" in m for m in messages if "pages in" in m)
    assert load_timing()["fake 1.0"]["one"]["free_gb_after"] == 3.14

    events.clear()
    parse_phase("pypdf", docs, cache, messages.append, free_memory=lambda: 3.0)
    assert events == ["parse one.pdf", "parse two.pdf"] or "warm up" not in events
    assert "warm up" not in events  # everything was cached: nothing to load libraries for


def test_the_report_shows_the_memory_it_saw_when_the_run_recorded_it() -> None:
    from eval.bakeoff import render_report

    results = fake_results()
    assert "Memory:" not in render_report(results)  # an older results file has none
    results["memory"] = {"at_start_gb": 6.2, "lowest_gb": 2.4, "stop_below_gb": 1.5}
    text = render_report(results)
    assert "Memory: 6.2 GB free at the start, lowest 2.4 GB during the run" in text
    assert "it stops below 1.5 GB" in text


# --- Docling in batches of pages -----------------------------------------------------------------


class FakeDoclingDocument:
    def __init__(self, pages) -> None:
        self.pages = pages

    def export_to_markdown(
        self, page_no=None, image_placeholder=None, included_content_layers=None
    ):
        return f"furniture {page_no}" if included_content_layers else f"page {page_no}"


class FakeConverter:
    """Behaves like Docling's converter: page numbers stay absolute, and a range that starts
    after the last page is an error."""

    def __init__(self, total: int, missing=(), fail_from: int | None = None) -> None:
        self.total, self.missing, self.fail_from = total, set(missing), fail_from
        self.calls: list = []

    def convert(self, path, page_range=None):
        from types import SimpleNamespace

        self.calls.append(page_range)
        first, last = page_range or (1, self.total)
        if first > self.total or (self.fail_from and first >= self.fail_from):
            raise RuntimeError("SECRET-DETAIL conversion failed")
        pages = {
            n: object() for n in range(first, min(last, self.total) + 1) if n not in self.missing
        }
        return SimpleNamespace(
            document=FakeDoclingDocument(pages), input=SimpleNamespace(page_count=self.total)
        )


def batched_parser(converter, batch_pages=25):
    pytest.importorskip("docling_core")
    parser = DoclingParser(batch_pages=batch_pages)
    parser._converter = converter
    return parser


@pytest.mark.parametrize(
    ("total", "batch", "expected_calls"),
    [
        # each request reaches one page before and one page after the batch it is for
        (60, 25, [(1, 26), (25, 51), (50, 76)]),
        (50, 25, [(1, 26), (25, 51)]),  # exactly two batches: no third, empty request
        (25, 25, [(1, 26)]),
        (1, 25, [(1, 26)]),
        (23, 10, [(1, 11), (10, 21), (20, 31)]),
        (9, 4, [(1, 5), (4, 9), (8, 13)]),
    ],
)
def test_docling_asks_for_consecutive_batches_and_stops_at_the_last_page(
    tmp_path: Path, total, batch, expected_calls
) -> None:
    converter = FakeConverter(total)
    result = batched_parser(converter, batch).parse(tmp_path / "x.pdf")
    assert converter.calls == expected_calls
    assert [p.page for p in result.pages] == list(range(1, total + 1))  # absolute, no gaps


def test_every_page_gets_its_own_text_and_left_out_text_from_its_own_batch(tmp_path: Path) -> None:
    result = batched_parser(FakeConverter(60), 25).parse(tmp_path / "x.pdf")
    assert [p.text for p in result.pages] == [f"page {n}" for n in range(1, 61)]
    assert [p.left_out for p in result.pages] == [f"furniture {n}" for n in range(1, 61)]


def test_without_a_batch_size_the_whole_file_is_converted_at_once(tmp_path: Path) -> None:
    converter = FakeConverter(60)
    result = batched_parser(converter, None).parse(tmp_path / "x.pdf")
    assert converter.calls == [None]
    assert [p.page for p in result.pages] == list(range(1, 61))


def test_the_default_batch_is_25_pages_and_it_is_not_part_of_the_cache_name() -> None:
    from eval.experiments.bakeoff_parsers import DOCLING_BATCH_PAGES

    assert DOCLING_BATCH_PAGES == 25 and DoclingParser().batch_pages == 25
    assert DoclingParser(batch_pages=10).name == DoclingParser(batch_pages=None).name


def test_a_batch_size_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        DoclingParser(batch_pages=0)


def test_a_page_missing_from_one_batch_is_marked_and_the_others_are_kept(tmp_path: Path) -> None:
    result = batched_parser(FakeConverter(30, missing={27}), 25).parse(tmp_path / "x.pdf")
    assert [p.error for p in result.pages if p.error] == ["missing from Docling output"]
    assert [p.page for p in result.pages if p.error] == [27]
    assert result.pages[26].text == "" and result.pages[27].text == "page 28"


def test_a_failure_in_a_later_batch_gives_no_partial_document(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError) as info:
        batched_parser(FakeConverter(60, fail_from=26), 25).parse(tmp_path / "x.pdf")
    assert "SECRET-DETAIL" not in str(info.value)  # only the kind of error


# --- the identity check ------------------------------------------------------------------------


def pages_of(*texts: str, left_out: str = "") -> list[PageText]:
    return [PageText(i + 1, t, left_out=left_out) for i, t in enumerate(texts)]


def test_identical_parses_compare_as_identical() -> None:
    from eval.bakeoff import compare_pages

    result = compare_pages(
        pages_of("a", "b", "c", left_out="h"), pages_of("a", "b", "c", left_out="h")
    )
    assert result == {"pages": 3, "identical": 3, "same_page_numbers": True, "differing": []}


def test_a_changed_page_is_named_with_the_size_of_the_difference() -> None:
    from eval.bakeoff import compare_pages

    result = compare_pages(pages_of("alpha", "beta", "gamma"), pages_of("alpha", "betX", "gamma!"))
    assert result["identical"] == 1
    assert [(d["page"], d["characters_changed"]) for d in result["differing"]] == [(2, 1), (3, 1)]


def test_a_changed_header_or_footer_text_counts_as_a_difference() -> None:
    from eval.bakeoff import compare_pages

    whole = [PageText(1, "same", left_out="Page 1 of 9")]
    batched = [PageText(1, "same", left_out="")]
    result = compare_pages(whole, batched)
    assert result["identical"] == 0 and result["differing"][0]["characters_changed"] == 11


def test_pages_with_shifted_numbers_or_a_missing_page_are_not_identical() -> None:
    from eval.bakeoff import compare_pages

    whole = pages_of("a", "b", "c")
    shifted = [PageText(p.page + 1, p.text) for p in whole]  # numbered from 2: not absolute
    result = compare_pages(whole, shifted)
    assert result["same_page_numbers"] is False and result["identical"] == 0
    missing = compare_pages(whole, whole[:2])
    assert missing["identical"] == 2 and [d["page"] for d in missing["differing"]] == [3]


def test_the_check_command_passes_when_batched_text_equals_the_whole_parse(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import json

    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache, file_sha256

    class Fake:
        name = "docling fake"
        batch_pages = 25
        text = "page text"

        def warm_up(self):
            pass

        def parse(self, path):
            return ParsedDocument(pages=[PageText(n, f"{self.text} {n}") for n in (1, 2, 3, 4, 5)])

    docs = fake_documents(tmp_path, ["one"])
    cache = ParseCache(tmp_path / "cache")
    cache.put(file_sha256(docs[0].path), "docling fake", Fake().parse(None), seconds=1.0)
    monkeypatch.setattr(bakeoff, "DoclingParser", Fake)
    monkeypatch.setattr(bakeoff, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(bakeoff, "BATCH_CHECKS", (("one", 2),))
    monkeypatch.setattr(bakeoff, "RESULTS_DIR", tmp_path / "out")
    monkeypatch.setattr(bakeoff, "BATCH_CHECK_FILE", tmp_path / "out" / "batch_check.json")

    assert main(["batchcheck", "--cache-dir", str(tmp_path / "cache")]) == 0
    out = capsys.readouterr().out
    assert "one" in out and "5 pages in 3 batches of 2: 5 of 5 pages identical" in out
    assert "ALL PAGES IDENTICAL" in out
    saved = json.loads((tmp_path / "out" / "batch_check.json").read_text(encoding="utf-8"))
    assert saved["all_identical"] is True and saved["documents"][0]["identical"] == 5

    Fake.text = "different"  # now the batched parse disagrees with the saved whole parse
    assert main(["batchcheck", "--cache-dir", str(tmp_path / "cache")]) == 1
    out = capsys.readouterr().out
    assert "DIFFERENCES FOUND" in out and "page 1: about" in out


def test_the_check_command_needs_a_saved_whole_document_parse(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    docs = fake_documents(tmp_path, ["one"])
    monkeypatch.setattr(bakeoff, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(bakeoff, "BATCH_CHECKS", (("one", 2),))
    assert main(["batchcheck", "--cache-dir", str(tmp_path / "empty")]) == 2
    assert "no whole-document Docling parse in the cache" in capsys.readouterr().out


def test_the_three_checked_documents_include_a_forced_boundary_and_the_real_batch_size() -> None:
    names = [name for name, _ in bakeoff.BATCH_CHECKS]
    sizes = [size for _, size in bakeoff.BATCH_CHECKS]
    assert names == ["ULTABEAUTY_2023Q4_EARNINGS", "lost-in-the-middle", "nist-ai-rmf-1-0"]
    assert sizes == [4, 5, 25]  # the first two cut through the document several times


# --- memory in the timings and the report ---------------------------------------------------------


def test_the_cpu_monitor_also_measures_memory() -> None:
    pytest.importorskip("psutil")
    from eval.bakeoff import CpuMonitor

    with CpuMonitor(interval=0.05) as monitor:
        time.sleep(0.2)
    assert monitor.peak_rss_gb and monitor.peak_rss_gb > 0
    assert monitor.lowest_free_gb and monitor.lowest_free_gb > 0
    assert monitor.process_peak_gb() >= monitor.peak_rss_gb - 0.01


def test_time_stats_report_the_highest_memory_and_how_many_were_measured() -> None:
    from eval.bakeoff import time_stats

    entries = [
        {
            "seconds": 10.0,
            "pages": 5,
            "process_peak_gb": 2.5,
            "lowest_free_gb": 2.9,
            "batch_pages": 25,
        },
        {
            "seconds": 10.0,
            "pages": 5,
            "process_peak_gb": 3.1,
            "lowest_free_gb": 2.2,
            "batch_pages": 25,
        },
        {"seconds": 10.0, "pages": 5},  # an earlier run: nothing measured, parsed whole
    ]
    stats = time_stats(entries)
    assert (stats["process_peak_gb"], stats["lowest_free_gb"]) == (3.1, 2.2)
    assert (stats["memory_measured"], stats["in_batches"]) == (2, 2)
    empty = time_stats([{"seconds": 1.0, "pages": 1}])
    assert empty["process_peak_gb"] is None and empty["lowest_free_gb"] is None


def test_the_report_describes_the_batches_and_their_identity_check() -> None:
    from eval.bakeoff import render_report

    results = fake_results()
    results["parsers"]["docling"]["timing"]["in_batches"] = 4
    results["parsers"]["docling"]["timing"]["documents"] = 15
    results["docling_batches"] = {
        "batch_pages": 25,
        "identity_check": {
            "documents": [
                {"document": "A", "batch_pages": 4, "pages": 9, "identical": 9},
                {"document": "B", "batch_pages": 25, "pages": 48, "identical": 48},
            ]
        },
    }
    text = render_report(results)
    assert "25 pages at a time, to limit memory; 4 of 15 documents were parsed that way" in text
    assert "57 of 57 pages byte-identical" in text and "`A` (batches of 4)" in text
    assert (
        "| parser | peak of the process (GB) | lowest free memory (GB) | documents measured |"
        in text
    )


def test_the_report_without_a_batch_record_says_whole_documents() -> None:
    from eval.bakeoff import docling_batches_text

    assert docling_batches_text({"parsers": {}}) == "whole documents at a time"


# --- the page-break limitation in the report ------------------------------------------------------


def page_break_check() -> dict:
    def page(number, whole, batched):
        return {"page": number, "text_whole": whole, "text_batched": batched}

    return {
        "documents": [
            {
                "document": "paper",
                "pages": 17,
                "differing": [
                    page(5, 4002, 3377),
                    page(6, 2643, 3269),
                    page(10, 3648, 3356),
                    page(11, 3991, 4284),
                ],  # fmt: skip
            },
            {"document": "tables", "pages": 9, "differing": []},
            {
                "document": "prose",
                "pages": 48,
                "differing": [page(25, 1375, 1257), page(26, 2543, 2662)],
            },
        ]
    }


def test_neighbouring_pages_that_differ_are_paired_and_the_move_is_measured() -> None:
    from eval.bakeoff import page_break_rows

    rows, differing, pages = page_break_rows(page_break_check())
    assert (differing, pages) == (6, 74)
    assert rows == [
        ["`paper`", "5 / 6", "4,002 to 3,377", "2,643 to 3,269", "625"],
        ["`paper`", "10 / 11", "3,648 to 3,356", "3,991 to 4,284", "292"],
        ["`prose`", "25 / 26", "1,375 to 1,257", "2,543 to 2,662", "118"],
    ]


def test_the_report_records_the_limitation_with_the_numbers_and_the_follow_up() -> None:
    from eval.bakeoff import render_report

    results = fake_results()
    results["docling_batches"] = {"batch_pages": 25, "identity_check": None,
                                  "page_break_check": page_break_check()}  # fmt: skip
    text = render_report(results)
    assert "## Known limitation: Docling files a paragraph under the page where it starts" in text
    assert "read each PDF page on its own, so they attribute text by printed page" in text
    assert "6 of 74 pages then differed" in text
    assert "| `paper` | 5 / 6 | 4,002 to 3,377 | 2,643 to 3,269 | 625 |" in text
    assert "Possible follow-up if Docling wins" in text
    assert text.index("Known limitation") < text.index("## Limits")


def test_the_report_has_no_limitation_section_without_the_saved_check() -> None:
    from eval.bakeoff import render_report

    assert "Known limitation" not in render_report(fake_results())


def test_the_batches_row_explains_the_overlap() -> None:
    from eval.bakeoff import docling_batches_text

    text = docling_batches_text({"parsers": {}, "docling_batches": {"batch_pages": 25}})
    assert "converts the page before and the page after it and discards them" in text


def test_the_per_document_table_gives_speed_for_each_parser_and_flags_disturbed_docling_runs() -> (
    None
):
    from eval.bakeoff import render_report, timing_rows

    results = fake_results()
    results["documents"] = ["D1", "D2", "D3"]

    def entry(seconds, pages, mean=None, peak=None, batch=None):
        return {"seconds": seconds, "pages": pages, "other_cpu_mean": mean,
                "other_cpu_peak": peak, "batch_pages": batch}  # fmt: skip

    results["parsers"]["pypdf"]["timing_by_document"] = {
        "D1": entry(1.0, 10), "D2": entry(2.0, 20), "D3": entry(3.0, 30)}  # fmt: skip
    results["parsers"]["pymupdf4llm"]["timing_by_document"] = {"D1": entry(5.0, 10)}
    results["parsers"]["docling"]["timing_by_document"] = {
        "D1": entry(50.0, 10, 17.5, 40.0),  # busy computer: disturbed
        "D2": entry(80.0, 20, 0.8, 3.0, 25),  # quiet, parsed in batches
    }
    rows = timing_rows(results)
    assert rows[0] == ["`D1`", "10", "0.10", "0.50", "5.00", "17.5 / 40.0 (disturbed)", "no"]
    assert rows[1] == ["`D2`", "20", "0.10", "n/a", "4.00", "0.8 / 3.0", "yes"]
    assert rows[2] == ["`D3`", "30", "0.10", "n/a", "n/a", "not measured", "no"]
    text = render_report(results)
    assert "| `D1` | 10 | 0.10 | 0.50 | 5.00 | 17.5 / 40.0 (disturbed) | no |" in text
    assert "Docling in batches" in text


# --- the decision rule for the structure-aware test --------------------------------------------


def scores(all_recall, golden_recall):
    return {"all": {"recall": all_recall}, "golden": {"recall": golden_recall}}


def test_the_rule_adopts_docling_only_with_a_five_point_gain_and_no_loss_on_the_golden_set() -> (
    None
):
    from eval.bakeoff import adoption_verdict

    baseline = scores(0.815, 1.0)
    assert adoption_verdict(scores(0.870, 1.0), baseline)["adopt"] is True
    assert adoption_verdict(scores(0.870, 0.990), baseline)["adopt"] is False  # lost ground
    assert (
        adoption_verdict(scores(0.860, 1.0), baseline)["adopt"] is False
    )  # 4.5 points: not enough
    assert adoption_verdict(scores(0.700, 1.0), baseline)["adopt"] is False  # worse overall


def test_exactly_five_points_counts_and_the_verdict_says_why() -> None:
    from eval.bakeoff import adoption_verdict

    verdict = adoption_verdict(scores(0.8, 0.9), scores(0.75, 0.9))  # a float trap: 0.8 - 0.75
    assert verdict["adopt"] is True and verdict["gain_all"] == 0.05 and verdict["gain_golden"] == 0
    missed = adoption_verdict(scores(0.79, 0.95), scores(0.75, 0.9))
    assert missed["big_enough"] is False and missed["golden_kept"] is True
    assert missed["adopt"] is False


def test_the_report_states_the_rule_with_the_measured_thresholds() -> None:
    from eval.bakeoff import ADOPTION_MIN_GAIN, render_report

    assert ADOPTION_MIN_GAIN == 0.05
    text = render_report(fake_results())  # pypdf recall 0.5 everywhere in the fake results
    assert "## Next test and its decision rule (fixed before the test was run)" in text
    assert "at least 5 points higher than pypdf's (0.500 above, so at least 0.550)" in text
    assert "on the golden set is not lower than pypdf's (0.500 above)" in text
    assert 'recorded as **"no gain, dropped"**' in text and "pypdf is kept for now" in text
    assert "MRR, the table questions on their own, speed and memory do not decide it" in text
    assert "nothing is parsed again" in text


# --- the structure-aware test ------------------------------------------------------------------


def test_chunk_sizes_are_summarised() -> None:
    from eval.bakeoff import size_summary

    summary = size_summary([50, 150, 200, 300, 800] + [400] * 5)
    assert summary == {"chunks": 10, "median": 400.0, "p90": 800, "largest": 800, "small": 1}
    assert size_summary([]) == {
        "chunks": 0,
        "median": None,
        "p90": None,
        "largest": None,
        "small": 0,
    }


def test_coverage_counts_words_lost_and_words_added() -> None:
    from eval.bakeoff import coverage
    from src.ingestion.chunking import Chunk

    pages = [PageText(1, "alpha beta gamma"), PageText(2, "delta")]
    chunks = [Chunk(0, "alpha beta", 2, (1,)), Chunk(1, "delta part label", 3, (2,))]
    result = coverage(pages, chunks)
    assert result == {"missing": 5, "added": 9, "of": 19}  # "gamma" lost; "part label" added


def test_the_saved_parse_reader_never_parses(tmp_path) -> None:
    from eval.bakeoff import CacheOnlyParser
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache, file_sha256

    docs = fake_documents(tmp_path, ["one", "two"])
    cache = ParseCache(tmp_path / "cache")
    reader = CacheOnlyParser(cache)
    saved = ParsedDocument(pages=[PageText(1, "# Heading\n\nsome words here")])
    cache.put(file_sha256(docs[0].path), reader.name, saved, seconds=1.0)

    assert reader.parse(docs[0].path) == saved
    with pytest.raises(ExtractionError) as info:
        reader.parse(docs[1].path)  # nothing saved for it: an error, never a parse
    assert "never parses" in str(info.value)
    assert reader.name == DoclingParser().name  # it finds the entries the real parser saved


def test_a_document_overview_has_counts_coverage_and_the_fixed_chunks_for_contrast() -> None:
    from eval.bakeoff import structure_overview

    pages = [
        PageText(
            1,
            f"# One\n\n{numbered_words(0, 30)}\n\n# Two\n\n{numbered_words(30, 30)}\n\n{table(5)}",
        )
    ]
    overview = structure_overview(pages, WordEncoder())  # type: ignore[arg-type]
    assert overview["sizes"]["chunks"] == 3 and overview["fixed_chunks"] == 1
    assert overview["stats"]["headings"] == 2 and overview["stats"]["tables"] == 1
    assert overview["coverage"]["missing"] == 0 and overview["with_section"] == 3
    assert overview["pages"] == 1


def test_the_dry_run_is_free_and_prints_counts_cost_and_the_rule(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from eval.datasets import EvalQuestion
    from src.common.types import ParsedDocument
    from src.ingestion.cache import ParseCache, file_sha256

    docs = fake_documents(tmp_path, ["one"])
    cache = ParseCache(tmp_path / "cache")
    page = "# Heading\n\nsome ordinary words in a paragraph of text here\n\n" + table(4)
    cache.put(
        file_sha256(docs[0].path),
        DoclingParser().name,
        ParsedDocument(pages=[PageText(1, page)]),
        1.0,
    )
    question = EvalQuestion(id="q1", dataset="golden", document="one", question="what is it?",
                            expected_answer="x", pages=[1], type="single_fact")  # fmt: skip
    monkeypatch.setattr(bakeoff, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(bakeoff, "BAKEOFF_DOCUMENTS", ["one"])
    monkeypatch.setattr(bakeoff, "load_datasets", lambda names: [question])
    monkeypatch.setattr(bakeoff, "get_settings", lambda: pytest.fail("the dry run needs no key"))
    monkeypatch.setattr(bakeoff, "OpenAIEmbedder", lambda key: pytest.fail("nothing is embedded"))

    assert main(["structure", "--cache-dir", str(tmp_path / "cache")]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing is parsed, embedded, stored or paid for" in out
    assert "TOTAL" in out and "text of the pages missing from the chunks: 0 characters" in out
    assert "the paid run would embed" in out and "cap $0.15" in out
    assert "at least 5 points above pypdf's and the golden set is not below it" in out


def test_the_dry_run_stops_if_a_document_has_no_saved_parse(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    docs = fake_documents(tmp_path, ["one"])
    monkeypatch.setattr(bakeoff, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(bakeoff, "BAKEOFF_DOCUMENTS", ["one"])
    assert main(["structure", "--cache-dir", str(tmp_path / "empty")]) == 2
    assert "no saved Docling parse" in capsys.readouterr().out  # it does not parse instead


def test_the_paid_run_needs_a_key_and_runs_only_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from types import SimpleNamespace

    from pydantic import SecretStr

    monkeypatch.setattr(bakeoff, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    assert main(["structure", "--yes"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out

    done = tmp_path / "structure.json"
    done.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bakeoff, "STRUCTURE_FILE", done)
    monkeypatch.setattr(
        bakeoff, "get_settings", lambda: SimpleNamespace(openai_api_key=SecretStr("sk-not-real"))
    )
    assert main(["structure", "--yes"]) == 2
    out = capsys.readouterr().out
    assert "already been run" in out and "--rerun" in out


def test_a_bad_cost_cap_is_refused_for_the_structure_test_too() -> None:
    with pytest.raises(SystemExit):
        main(["structure", "--max-cost-usd", "0"])


def test_the_verdict_says_adopted_or_no_gain_dropped_with_the_numbers() -> None:
    from eval.bakeoff import adoption_verdict, format_verdict

    yes = format_verdict(adoption_verdict(scores(0.90, 1.0), scores(0.82, 1.0)))
    assert "overall recall@5 +8.0 points against pypdf (needs at least +5): yes" in yes
    assert "golden recall@5 +0.0 points (needs at least 0): yes" in yes
    assert yes.endswith("VERDICT: Docling is adopted for the full parse.")
    no = format_verdict(adoption_verdict(scores(0.84, 0.97), scores(0.82, 1.0)))
    assert "+2.0 points" in no and ": no" in no and "-3.0 points" in no
    assert no.endswith('VERDICT: "no gain, dropped": pypdf is kept for now.')


def test_the_report_ends_with_exactly_one_newline_and_has_no_trailing_spaces() -> None:
    """The pre-commit hooks reject a file that ends with a blank line or has trailing spaces."""
    from eval.bakeoff import render_report

    text = render_report(fake_results())
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert all(line == line.rstrip() for line in text.splitlines())


# --- the result of the structure-aware test in the report -----------------------------------------


def fake_structure_test() -> dict:
    from eval.bakeoff import adoption_verdict, summarize_rows

    def arm(recall, golden_recall):
        rows = [
            row("g1", "golden", True, golden_recall, golden_recall),
            row("g2", "golden", False, golden_recall, golden_recall),
            row("f1", "financebench", True, recall, recall),
            row("f2", "financebench", False, recall, recall),
        ]
        return {"retrieval": summarize_rows(rows), "rows": rows}

    arms = {"pypdf": arm(0.8, 1.0), "docling": arm(0.7, 0.9), "docling-structure": arm(0.6, 0.9)}
    return {
        "created": "2026-11-30T12:00:00+00:00",
        "code": {"commit": "abc1234", "uncommitted_changes": False},
        "questions": {"answerable": 4, "table": 2},
        "arms": arms,
        "verdict": adoption_verdict(
            arms["docling-structure"]["retrieval"], arms["pypdf"]["retrieval"]
        ),
        "paired": {
            "docling-structure vs pypdf": {"a_better": 0, "b_better": 3, "same": 1},
            "docling-structure vs docling": {"a_better": 1, "b_better": 2, "same": 1},
        },  # fmt: skip
        "chunks": {
            "documents": 15,
            "chunks": 2797,
            "tokens": 762626,
            "small": 704,
            "tables": 607,
            "tables_split": 69,
            "rows_split": 0,
            "missing_characters": 0,
        },  # fmt: skip
        "spent_usd": 0.01529312,
        "max_cost_usd": 0.15,
    }


def test_the_report_shows_the_structure_test_with_the_verdict_exactly_as_the_rule_gives_it() -> (
    None
):
    from eval.bakeoff import adoption_verdict, format_verdict, render_report

    results = fake_results()
    results["structure_test"] = fake_structure_test()
    text = render_report(results)
    assert "## Result of the structure-aware test" in text
    assert "| Docling, structure-aware chunks | 0.750 | 0.900 | 0.600 |" in text  # recall@5 row
    assert "| pypdf, fixed chunks | 1.000 | 1.000 |" not in text  # not mixed up with another arm
    verdict = fake_structure_test()["verdict"]
    assert verdict["adopt"] is False
    assert format_verdict(verdict) in text
    assert 'VERDICT: "no gain, dropped": pypdf is kept for now.' in text
    assert "| structure-aware Docling vs pypdf | 0 | 3 | 1 |" in text
    assert (
        "2,797 chunks from 15 documents (762,626 tokens" in text and "704 of them under 100" in text
    )
    assert "Spend: $0.0153 of embeddings (cap $0.15)" in text
    assert text.index("Next test and its decision rule") < text.index(
        "Result of the structure-aware"
    )
    assert adoption_verdict is not None


def test_the_report_has_no_structure_result_before_the_test_was_run() -> None:
    from eval.bakeoff import render_report

    assert "Result of the structure-aware test" not in render_report(fake_results())


def test_the_saved_structure_result_is_added_to_the_written_report(tmp_path, monkeypatch) -> None:
    import json

    results = tmp_path / "results.json"
    results.write_text(json.dumps(fake_results()), encoding="utf-8")
    structure = tmp_path / "structure.json"
    structure.write_text(json.dumps(fake_structure_test()), encoding="utf-8")
    monkeypatch.setattr(bakeoff, "RESULTS_FILE", results)
    monkeypatch.setattr(bakeoff, "STRUCTURE_FILE", structure)
    out = tmp_path / "bakeoff.md"
    assert main(["report", "--out", str(out)]) == 0
    assert "Result of the structure-aware test" in out.read_text(encoding="utf-8")
