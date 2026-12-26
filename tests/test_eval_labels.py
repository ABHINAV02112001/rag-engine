"""The label of row 8: the rules, and the check that the code gives exactly the labels that the
notes (eval/notes/retrieval.md) wrote down before any run. Names only: no database, no OpenAI."""

import re
from pathlib import Path

import pytest

from eval.labels import (
    COMPANIES,
    GOLDEN_LABELS,
    LABEL_VERSION,
    embedded_text,
    label_for,
)
from src.ingestion.corpus import load_corpus

NOTES = Path(__file__).resolve().parents[1] / "eval" / "notes" / "retrieval.md"
LABEL_ROW = re.compile(r"^\| `([^`]+)` \| (.+) \|$")


def table_after(header: str) -> list[tuple[str, str]]:
    """The rows of the table that starts at the line ``header`` in the notes."""
    lines = NOTES.read_text(encoding="utf-8").splitlines()
    start = lines.index(header)
    assert lines[start + 1].startswith("| ---")
    rows = []
    for line in lines[start + 2 :]:
        found = LABEL_ROW.match(line)
        if not found:
            break
        rows.append((found.group(1), found.group(2)))
    return rows


def manifest_names() -> list[str]:
    return sorted(d.document for d in load_corpus())


# --- the notes and the code agree --------------------------------------------------------------


def test_the_code_gives_exactly_the_87_labels_written_in_the_notes() -> None:
    written = dict(
        table_after("| Stored document name | Label put in front of every chunk of it |")
    )
    assert len(written) == 87
    assert {name: label_for(name) for name in written} == written


def test_the_notes_and_the_corpus_list_the_same_87_documents() -> None:
    written = [
        n
        for n, _ in table_after(
            "| Stored document name | Label put in front of every chunk of it |"
        )
    ]
    assert sorted(written) == manifest_names() and len(manifest_names()) == 87


def test_the_company_table_in_the_notes_is_the_one_in_the_code() -> None:
    written = dict(table_after("| Company part of the name (any capitals) | Shown as |"))
    assert written == COMPANIES and len(COMPANIES) == 32


def test_the_version_is_the_one_the_notes_name() -> None:
    assert LABEL_VERSION == "meta-v1"
    assert "`meta-v1`" in NOTES.read_text(encoding="utf-8")


# --- the rules ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("3M_2018_10K", "Document: 3M, annual report (Form 10-K), fiscal year 2018."),
        (
            "JPMORGAN_2021Q1_10Q",
            "Document: JPMorgan Chase, quarterly report (Form 10-Q), fiscal year 2021, quarter 1.",
        ),
        (
            "AMCOR_2023Q2_10Q",
            "Document: Amcor, quarterly report (Form 10-Q), fiscal year 2023, quarter 2.",
        ),
        (
            "PEPSICO_2023Q1_EARNINGS",
            "Document: PepsiCo, earnings release, fiscal year 2023, quarter 1.",
        ),
        (
            "JOHNSON_JOHNSON_2022_10K",
            "Document: Johnson & Johnson, annual report (Form 10-K), fiscal year 2022.",
        ),
        (
            "FOOTLOCKER_2022_8K_dated_2022-08-19",
            "Document: Foot Locker, current report (Form 8-K), dated 2022-08-19.",
        ),
        (
            "FOOTLOCKER_2022_8K_dated-2022-05-20",
            "Document: Foot Locker, current report (Form 8-K), dated 2022-05-20.",
        ),
        (
            "BLOCK_2016_10K",
            "Document: Block (formerly Square), annual report (Form 10-K), fiscal year 2016.",
        ),
        (
            "BLOCK_2020_10K",
            "Document: Block (formerly Square), annual report (Form 10-K), fiscal year 2020.",
        ),
        (
            "nist-ai-rmf-1-0",
            "Document: NIST, Artificial Intelligence Risk Management Framework "
            "(AI RMF 1.0), NIST AI 100-1.",
        ),
    ],
)
def test_the_labels_of_the_odd_names(name: str, label: str) -> None:
    assert label_for(name) == label


def test_the_company_is_looked_up_whatever_the_capitals() -> None:
    assert label_for("Pfizer_2023Q2_10Q").startswith("Document: Pfizer, quarterly report")
    assert label_for("PFIZER_2021_10K").startswith("Document: Pfizer, annual report")
    assert label_for("pfizer_2021_10K") == label_for("PFIZER_2021_10K")


def test_the_three_golden_labels_are_written_by_hand_and_nothing_else_is_golden() -> None:
    assert set(GOLDEN_LABELS) == {"fed-mpr-2026-07", "lost-in-the-middle", "nist-ai-rmf-1-0"}
    for name, label in GOLDEN_LABELS.items():
        assert label_for(name) == label
    with pytest.raises(ValueError):
        label_for("nist-ai-rmf-2-0")


@pytest.mark.parametrize(
    "name",
    [
        "UNKNOWNCO_2022_10K",  # a company that is not in the table: nothing is guessed
        "3M_10K",  # no year
        "3M_2022",  # no filing type
        "3M_2022_10X",  # a filing type that has no rule
        "3M_2022Q2_10K",  # an annual report has no quarter
        "3M_2022_10Q",  # a quarterly report needs its quarter
        "3M_2022_EARNINGS",  # so does an earnings release
        "3M_2022Q5_10Q",  # there is no quarter 5
        "3M_2022_8K",  # a current report needs its date
        "3M_2022_8K_dated-2021-12-31",  # whose year must be the year of the name
        "3M_2022Q1_8K_dated-2022-01-31",  # and has no quarter
        "3M_2022_10K_extra",  # nothing after the type
        "",
    ],
)
def test_a_name_that_follows_no_rule_is_an_error(name: str) -> None:
    with pytest.raises(ValueError):
        label_for(name)


def test_every_label_is_one_line_that_starts_and_ends_the_same_way() -> None:
    for name in manifest_names():
        label = label_for(name)
        assert label.startswith("Document: ") and label.endswith(".") and "\n" not in label


def test_no_two_documents_share_a_label() -> None:
    labels = [label_for(n) for n in manifest_names()]
    assert len(set(labels)) == len(labels) == 87


# --- the text that is embedded -----------------------------------------------------------------


def test_the_embedded_text_is_the_label_a_blank_line_and_the_chunk_exactly_as_stored() -> None:
    label = label_for("3M_2018_10K")
    chunk = "  Net sales were $32.8 billion.\nSecond line.  "
    assert embedded_text(label, chunk) == label + "\n\n" + chunk
    assert embedded_text(label, chunk).endswith(chunk)  # the chunk is not stripped or changed
    assert embedded_text(label, chunk).count("\n\n") == 1 + chunk.count("\n\n")


def test_the_label_text_alone_never_changes_the_stored_chunk() -> None:
    chunk = "chunk text"
    embedded_text("Document: X, annual report (Form 10-K), fiscal year 2020.", chunk)
    assert chunk == "chunk text"


# --- the links between the notes ------------------------------------------------------------------


def anchors(path: Path) -> set[str]:
    """The addresses GitHub gives the headings of a Markdown file (code blocks left out)."""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    found: list[str] = []
    for heading in re.findall(r"^#{1,6} (.+)$", text, re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        repeats = sum(1 for f in found if f == slug or re.fullmatch(rf"{re.escape(slug)}-\d+", f))
        found.append(f"{slug}-{repeats}" if repeats else slug)
    return set(found)


# By name, not by pattern: docs/ can hold files that are not part of the repository.
DOCS_PAGES = ("decisions", "evaluation", "how-it-works", "limits", "results", "security", "setup")


def test_every_link_in_the_readme_the_docs_and_the_notes_leads_somewhere() -> None:
    root = Path(__file__).resolve().parents[1]
    pages = [root / "README.md", *(root / "eval").glob("*.md"), *(root / "eval/notes").glob("*.md")]
    assert len(pages) == 9
    pages += [root / "docs" / f"{name}.md" for name in DOCS_PAGES]
    checked, broken = 0, []
    for page in pages:
        text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            if link.startswith("http"):
                continue
            checked += 1
            file, _, anchor = link.partition("#")
            target = (page.parent / file).resolve() if file else page
            if not target.exists() or (anchor and anchor not in anchors(target)):
                broken.append(f"{page.name}: {link}")
    assert broken == []
    assert checked > 40
