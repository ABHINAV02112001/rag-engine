import hashlib

import pytest

from src.generation.answer import (
    ABSTAIN_REPLY,
    ANSWER_PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_prompt,
    format_pages,
    format_source,
    is_abstention,
)
from src.retrieval.vector import SearchHit


def hit(
    rank: int,
    document: str,
    pages: tuple[int, ...],
    text: str,
    *,
    section: tuple[str, ...] = (),
    source_format: str = "pdf",
) -> SearchHit:
    return SearchHit(
        chunk_id=rank,
        document=document,
        pages=pages,
        text=text,
        distance=0.3,
        rank=rank,
        section=section,
        source_format=source_format,
    )


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ([7], "page 7"),
        ([4, 5], "pages 4-5"),
        ([4, 5, 6], "pages 4-6"),
        ([5, 4], "pages 4-5"),
        ([4, 9], "pages 4, 9"),
        ([3, 3], "page 3"),
        ([10, 12, 13], "pages 10, 12, 13"),
    ],
)
def test_pages_are_written_the_way_a_person_would(pages: list[int], expected: str) -> None:
    assert format_pages(pages) == expected


def test_the_prompt_lists_each_passage_with_its_source_then_the_question() -> None:
    hits = [
        hit(1, "WALMART_2019_10K", (4, 5), "First passage text."),
        hit(2, "NIKE_2021_10K", (88,), "Second passage text."),
    ]
    system, user = build_prompt("What was the revenue?", hits)

    assert user.startswith(
        "Context:\n\n[Source 1: WALMART_2019_10K, pages 4-5]\nFirst passage text."
    )
    assert "[Source 2: NIKE_2021_10K, page 88]\nSecond passage text." in user
    assert user.index("Source 1") < user.index("Source 2") < user.index("Question:")
    assert user.endswith("Question: What was the revenue?")
    assert user.count("What was the revenue?") == 1
    assert system == SYSTEM_PROMPT


def test_the_system_prompt_says_to_use_only_the_context_and_how_to_abstain() -> None:
    assert "only the context" in SYSTEM_PROMPT
    assert f"reply exactly: {ABSTAIN_REPLY}" in SYSTEM_PROMPT


def test_the_model_is_given_no_instructions_about_tools_or_formats_beyond_the_task() -> None:
    assert "tool" not in SYSTEM_PROMPT.lower()


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know.",
        "I don't know",
        "I don’t know.",  # curly apostrophe
        "  i DON'T know  ",
        "I do not know the answer.",
        "I don't know. The context only covers 2019.",
    ],
)
def test_replies_that_say_the_answer_is_missing_count_as_abstentions(reply: str) -> None:
    assert is_abstention(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Revenue was $5.2 billion.",
        "",
        "I know the answer: 42.",
        "The answer is that I don't know.",  # does not start that way
        "Don't know is not what the context says.",
    ],
)
def test_real_answers_are_not_abstentions(reply: str) -> None:
    assert not is_abstention(reply)


# --- PDF prompts must not change at all ----------------------------------------------------------
#
# GOLDEN_* was recorded from build_prompt as it was BEFORE formats without pages were added
# (the same four hits, built the old way, with no section and no source_format). The answer
# prompt version is still "v1", so cached answers and eval results stay valid: for PDF sources
# the text sent to the model must be identical, byte for byte.

GOLDEN_QUESTION = "What was the revenue, and why?"
GOLDEN_SYSTEM_SHA256 = "03d3dbe286662bb7a2b3f746e5f979b7ea81e40a349e68b6778cc07b34621ab5"
GOLDEN_USER_SHA256 = "a209a245faf44675e64d85f6dcc4ede43cffd7085af9cb598e7e3b52eac5a6be"
GOLDEN_USER = (
    "Context:\n\n"
    "[Source 1: WALMART_2019_10K, pages 4-5]\nNet sales were $514.4 billion,\nup 2.8%.\n\n"
    "[Source 2: NIKE_2021_10K, page 88]\n"
    "Revenue: €1.234 – “quoted” 日本語 text.\n\n"
    "[Source 3: lost-in-the-middle, pages 3, 9, 10]\nLine one.\n\nLine two after a blank line.\n\n"
    "[Source 4: NIST_AI_RMF, pages 12-14]\n  leading spaces and trailing spaces  \n\n"
    "Question: What was the revenue, and why?"
)


def old_style_hit(rank, document, pages, text) -> SearchHit:
    """A hit built exactly the way it was before the new fields existed."""
    return SearchHit(
        chunk_id=rank, document=document, pages=pages, text=text, distance=0.1 * rank, rank=rank
    )


GOLDEN_HITS = [
    old_style_hit(1, "WALMART_2019_10K", (4, 5), "Net sales were $514.4 billion,\nup 2.8%."),
    old_style_hit(2, "NIKE_2021_10K", (88,), "Revenue: €1.234 – “quoted” 日本語 text."),
    old_style_hit(3, "lost-in-the-middle", (3, 9, 10), "Line one.\n\nLine two after a blank line."),
    old_style_hit(4, "NIST_AI_RMF", (12, 13, 14), "  leading spaces and trailing spaces  "),
]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_prompt_for_pdf_sources_is_byte_for_byte_what_it_was_before() -> None:
    system, user = build_prompt(GOLDEN_QUESTION, GOLDEN_HITS)
    assert user == GOLDEN_USER
    assert sha256(user) == GOLDEN_USER_SHA256  # recorded from the code before the change
    assert sha256(system) == GOLDEN_SYSTEM_SHA256
    assert ANSWER_PROMPT_VERSION == "v1"


def test_a_pdf_hit_that_says_it_is_a_pdf_gives_the_same_prompt_as_one_that_does_not() -> None:
    explicit = [
        hit(h.rank, h.document, h.pages, h.text, source_format="pdf", section=())
        for h in GOLDEN_HITS
    ]
    assert build_prompt(GOLDEN_QUESTION, explicit) == build_prompt(GOLDEN_QUESTION, GOLDEN_HITS)


def test_a_pdf_is_always_cited_by_page_even_if_a_section_were_present() -> None:
    odd = [hit(1, "REPORT", (7,), "Text.", section=("Part A", "Part B"), source_format="pdf")]
    assert build_prompt("Q?", odd)[1].startswith("Context:\n\n[Source 1: REPORT, page 7]\nText.")


def test_the_system_prompt_text_is_unchanged() -> None:
    assert SYSTEM_PROMPT == (
        "You answer questions using only the context provided with the question. "
        "If the context does not contain the answer, reply exactly: I don't know. "
        "Otherwise answer concisely and precisely, and give any figures exactly as written in "
        "the context."
    )


# --- sources without pages: cited by file name and section -------------------------------------


@pytest.mark.parametrize("source_format", ["markdown", "text", "html", "docx"])
def test_a_source_without_pages_is_cited_by_file_name_and_section(source_format) -> None:
    h = hit(
        2,
        "report.x",
        (1,),
        "Body.",
        section=("Annual report", "Results"),
        source_format=source_format,
    )
    assert format_source(h) == "report.x, section Annual report > Results"
    assert build_prompt("Q?", [h])[1].startswith(
        "Context:\n\n[Source 2: report.x, section Annual report > Results]\nBody."
    )


@pytest.mark.parametrize("section", [(), ("Only heading",)])
def test_the_citation_names_the_section_only_when_there_is_one(section) -> None:
    h = hit(1, "notes.md", (1,), "Body.", section=section, source_format="markdown")
    expected = "notes.md, section Only heading" if section else "notes.md"
    assert format_source(h) == expected


def test_a_source_without_headings_shows_just_the_file_name_and_never_page_1() -> None:
    h = hit(1, "plain.txt", (1,), "Body.", source_format="text")
    user = build_prompt("Q?", [h])[1]
    assert "[Source 1: plain.txt]\nBody." in user and "page" not in user


def test_pdf_and_other_sources_can_be_mixed_in_one_prompt() -> None:
    hits = [
        hit(1, "WALMART_2019_10K", (4, 5), "Pdf text."),
        hit(2, "notes.docx", (1,), "Docx text.", section=("Plan",), source_format="docx"),
        hit(3, "page.html", (1,), "Html text.", source_format="html"),
    ]
    user = build_prompt("Q?", hits)[1]
    assert "[Source 1: WALMART_2019_10K, pages 4-5]\nPdf text." in user
    assert "[Source 2: notes.docx, section Plan]\nDocx text." in user
    assert "[Source 3: page.html]\nHtml text." in user


def test_the_pdf_citation_for_the_command_line_is_the_same_text_as_before() -> None:
    assert format_source(old_style_hit(1, "WALMART_2019_10K", (4, 5), "x")) == (
        "WALMART_2019_10K, pages 4-5"
    )
