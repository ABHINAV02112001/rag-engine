import pytest

from src.generation.answer import (
    ABSTAIN_REPLY,
    SYSTEM_PROMPT,
    build_prompt,
    format_pages,
    is_abstention,
)
from src.retrieval.vector import SearchHit


def hit(rank: int, document: str, pages: tuple[int, ...], text: str) -> SearchHit:
    return SearchHit(
        chunk_id=rank, document=document, pages=pages, text=text, distance=0.3, rank=rank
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
