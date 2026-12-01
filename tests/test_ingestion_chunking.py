import pytest

from src.ingestion.chunking import Chunk, TiktokenEncoder, chunk_pages


class WordEncoder:
    """A fake tokenizer: one token per word. Keeps the tests exact and offline."""

    def __init__(self) -> None:
        self._words: list[str] = []
        self._ids: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self._ids:
                self._ids[word] = len(self._words)
                self._words.append(word)
            ids.append(self._ids[word])
        return ids

    def decode(self, tokens: list[int]) -> str:
        return " ".join(self._words[t] for t in tokens)


def words(start: int, count: int) -> str:
    """Text whose words are numbered, so a chunk shows exactly which tokens it holds."""
    return " ".join(f"w{i}" for i in range(start, start + count))


def first_and_last(chunk: Chunk) -> tuple[str, str]:
    parts = chunk.text.split()
    return parts[0], parts[-1]


def test_short_text_is_one_chunk() -> None:
    chunks = chunk_pages([(1, words(0, 50))], WordEncoder())
    assert len(chunks) == 1
    assert chunks[0].pages == (1,)
    assert chunks[0].token_count == 50
    assert chunks[0].index == 0


def test_chunks_are_800_tokens_and_overlap_by_100() -> None:
    # 2000 tokens: windows start at 0, 700 and 1400, the last one cut short at the end.
    chunks = chunk_pages([(1, words(0, 2000))], WordEncoder())
    assert [c.token_count for c in chunks] == [800, 800, 600]
    assert [first_and_last(c) for c in chunks] == [
        ("w0", "w799"),
        ("w700", "w1499"),
        ("w1400", "w1999"),
    ]
    assert chunks[0].text.split()[-100:] == chunks[1].text.split()[:100]  # the shared 100 tokens
    assert [c.index for c in chunks] == [0, 1, 2]


@pytest.mark.parametrize(
    ("total", "expected_chunks"),
    [(800, 1), (801, 2), (700, 1), (1500, 2), (1501, 3)],
)
def test_edges_of_the_window(total: int, expected_chunks: int) -> None:
    assert len(chunk_pages([(1, words(0, total))], WordEncoder())) == expected_chunks


def test_a_chunk_lists_every_page_it_touches() -> None:
    # Three pages of 500 tokens each: tokens 0-499, 500-999 and 1000-1499.
    pages = [(1, words(0, 500)), (2, words(500, 500)), (3, words(1000, 500))]
    chunks = chunk_pages(pages, WordEncoder())
    assert [c.pages for c in chunks] == [(1, 2), (2, 3)]  # tokens 0-799, then 700-1499


def test_page_numbers_come_from_the_input_not_from_position() -> None:
    chunks = chunk_pages([(7, words(0, 10)), (9, words(10, 10))], WordEncoder())
    assert chunks[0].pages == (7, 9)


def test_pages_without_text_add_nothing() -> None:
    pages = [(1, ""), (2, words(0, 20)), (3, "   \n  "), (4, words(20, 20))]
    chunks = chunk_pages(pages, WordEncoder())
    assert len(chunks) == 1
    assert chunks[0].pages == (2, 4)
    assert chunks[0].token_count == 40


def test_no_text_means_no_chunks() -> None:
    assert chunk_pages([], WordEncoder()) == []
    assert chunk_pages([(1, ""), (2, "  ")], WordEncoder()) == []


def test_every_token_ends_up_in_some_chunk() -> None:
    chunks = chunk_pages([(1, words(0, 3333))], WordEncoder())
    seen = {w for c in chunks for w in c.text.split()}
    assert seen == {f"w{i}" for i in range(3333)}


def test_custom_sizes() -> None:
    chunks = chunk_pages([(1, words(0, 25))], WordEncoder(), chunk_tokens=10, overlap_tokens=2)
    assert [first_and_last(c) for c in chunks] == [("w0", "w9"), ("w8", "w17"), ("w16", "w24")]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_bad_sizes_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_pages([(1, "a b c")], WordEncoder(), chunk_tokens=size, overlap_tokens=overlap)


# --- the real tokenizer (skipped if its data cannot be loaded, which needs network once) ----


@pytest.fixture(scope="module")
def real_encoder() -> TiktokenEncoder:
    try:
        return TiktokenEncoder()
    except Exception:
        pytest.skip("tokenizer data could not be loaded")


def test_the_embedding_model_uses_cl100k_base(real_encoder: TiktokenEncoder) -> None:
    assert real_encoder.name == "cl100k_base"


def test_the_real_tokenizer_round_trips_and_treats_special_text_as_plain_text(
    real_encoder: TiktokenEncoder,
) -> None:
    text = "Revenue was $5.2 billion <|endoftext|> in 2022."
    assert real_encoder.decode(real_encoder.encode(text)) == text


def test_real_chunks_stay_close_to_800_tokens(real_encoder: TiktokenEncoder) -> None:
    text = " ".join(f"word{i} and some more ordinary text" for i in range(1500))
    chunks = chunk_pages([(1, text)], real_encoder)
    assert len(chunks) > 1
    assert all(c.token_count <= 802 for c in chunks)  # decoding can shift a boundary slightly
    assert chunks[0].token_count >= 798


# --- structure-aware chunks ------------------------------------------------------------------


def structured(pages, cap=800):
    from src.ingestion.chunking import chunk_structured

    return chunk_structured(pages, WordEncoder(), cap)


def table(rows: int, columns: int = 3, start: int = 0) -> str:
    """A Markdown table with a header row and numbered cells: one token per word."""
    header = "| " + " | ".join(f"col{c}" for c in range(columns)) + " |"
    separator = "| " + " | ".join("---" for _ in range(columns)) + " |"
    body = [
        "| " + " | ".join(f"r{start + r}c{c}" for c in range(columns)) + " |" for r in range(rows)
    ]
    return "\n".join([header, separator, *body])


def test_a_heading_starts_a_new_chunk_and_the_chunk_records_its_section() -> None:
    chunks = structured([(1, "# Alpha\n\nfirst words here\n\n# Beta\n\nsecond words here")])
    assert [c.text for c in chunks] == [
        "# Alpha\n\nfirst words here",
        "# Beta\n\nsecond words here",
    ]
    assert [c.section for c in chunks] == [("Alpha",), ("Beta",)]
    assert [c.index for c in chunks] == [0, 1]


def test_the_section_path_follows_the_heading_levels() -> None:
    page = "# A\n\n## B\n\ntext b\n\n## C\n\ntext c\n\n### D\n\ntext d\n\n# E\n\ntext e"
    sections = [c.section for c in structured([(1, page)])]
    assert sections == [("A", "B"), ("A", "C"), ("A", "C", "D"), ("E",)]


def test_a_heading_with_nothing_under_it_is_carried_into_the_next_chunk() -> None:
    chunks = structured([(1, "# Part\n\n## Section\n\nbody words")])
    assert len(chunks) == 1  # no chunk is a bare heading
    assert chunks[0].text == "# Part\n\n## Section\n\nbody words"
    assert chunks[0].section == ("Part", "Section")


def test_paragraphs_are_packed_up_to_the_limit_and_the_next_chunk_keeps_the_section() -> None:
    page = f"# Heading\n\n{words(0, 300)}\n\n{words(300, 300)}\n\n{words(600, 300)}"
    chunks = structured([(1, page)])
    assert [c.token_count for c in chunks] == [602, 300]  # "# Heading" is two tokens
    assert chunks[1].text == words(600, 300)  # the heading is not repeated in the text
    assert [c.section for c in chunks] == [("Heading",), ("Heading",)]


def test_every_chunk_is_within_the_limit() -> None:
    page = "# H\n\n" + "\n\n".join(words(i * 90, 90) for i in range(30))
    assert all(c.token_count <= 800 for c in structured([(1, page)]))


def test_a_section_that_runs_over_several_pages_lists_every_page() -> None:
    chunks = structured([(3, f"# S\n\n{words(0, 50)}"), (4, words(50, 50)), (5, words(100, 50))])
    assert len(chunks) == 1 and chunks[0].pages == (3, 4, 5)


def test_structured_page_numbers_come_from_the_input_not_from_position() -> None:
    chunks = structured([(17, "# A\n\nalpha text"), (42, "# B\n\nbeta text")])
    assert [c.pages for c in chunks] == [(17,), (42,)]


def test_a_table_is_one_chunk_apart_from_the_text_around_it() -> None:
    # more than a caption's length above the table, so it is text of its own
    page = f"# Results\n\nbefore {words(0, 60)}\n\n{table(10)}\n\nafter {words(60, 20)}"
    chunks = structured([(1, page)])
    assert len(chunks) == 3
    assert chunks[1].text == table(10)  # the whole table, nothing else
    assert chunks[0].text.endswith(words(0, 60)) and chunks[2].text.endswith(words(60, 20))
    assert all(c.section == ("Results",) for c in chunks)


def test_a_short_line_above_a_table_is_its_caption_and_stays_with_it() -> None:
    page = f"# R\n\nTable 4. Net income by year\n\n{table(5)}"
    [chunk] = structured([(1, page)])
    assert chunk.text == f"# R\n\nTable 4. Net income by year\n{table(5)}"


def test_a_long_paragraph_above_a_table_is_not_a_caption() -> None:
    page = f"# R\n\n{words(0, 40)}\n\n{table(5)}"
    chunks = structured([(1, page)])
    assert [c.text for c in chunks] == [f"# R\n\n{words(0, 40)}", table(5)]


def test_a_table_over_the_limit_is_cut_between_rows_with_its_header_on_every_piece() -> None:
    from src.ingestion.chunking import chunk_structured_with_stats

    big = table(100)  # 3 header words + 300 cells: far over a limit of 40
    chunks, stats = chunk_structured_with_stats(
        [(2, f"# T\n\nTable 1. Sales\n\n{big}")], WordEncoder(), 40
    )
    pieces = [c for c in chunks if "(table, part" in c.text]
    n = len(pieces)
    assert n > 2 and stats.tables == 1 and stats.tables_split == 1 and stats.table_pieces == n
    for k, chunk in enumerate(pieces, start=1):
        lines = chunk.text.split("\n")
        assert lines[0] == f"(table, part {k} of {n})"  # the label
        assert lines[1] == "Table 1. Sales"  # the caption, repeated
        assert lines[2:4] == ["| col0 | col1 | col2 |", "| --- | --- | --- |"]  # the header
        assert chunk.token_count <= 40
        assert chunk.pages == (2,) and chunk.section == ("T",)
    rows = [line for c in pieces for line in c.text.split("\n")[4:]]
    assert rows == big.split("\n")[2:]  # every row once, in order, none cut


def test_a_row_that_is_too_big_alone_is_cut_by_tokens_and_counted() -> None:
    from src.ingestion.chunking import chunk_structured_with_stats

    huge_row = "| " + " | ".join(f"w{i}" for i in range(100)) + " |"
    text = f"| h1 | h2 |\n| --- | --- |\n| a | b |\n{huge_row}\n| c | d |"
    chunks, stats = chunk_structured_with_stats([(1, text)], WordEncoder(), 30)
    assert stats.rows_split == 1 and stats.tables_split == 1
    assert all(c.token_count <= 30 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"w{i}" in joined for i in range(100))  # no word of the row was lost
    assert "| a | b |" in joined and "| c | d |" in joined


def test_a_paragraph_over_the_limit_is_cut_at_sentence_ends() -> None:
    from src.ingestion.chunking import chunk_structured_with_stats

    sentences = [f"{words(i * 10, 10)}." for i in range(12)]  # 120 tokens, 12 sentences
    chunks, stats = chunk_structured_with_stats([(1, " ".join(sentences))], WordEncoder(), 50)
    assert stats.paragraphs_split == 1 and len(chunks) == 3
    assert all(c.token_count <= 50 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)  # cut at sentence ends, not mid-sentence
    assert " ".join(c.text for c in chunks) == " ".join(sentences)


def test_a_table_that_continues_on_the_next_page_is_two_tables() -> None:
    chunks = structured([(1, table(4)), (2, table(4, start=4))])
    assert [c.pages for c in chunks] == [(1,), (2,)]


def test_no_word_of_the_page_text_is_lost() -> None:
    from collections import Counter

    page = (
        f"# One\n\nintro {words(0, 30)}\n\n## Two\n\n{words(30, 500)}\n\n{words(530, 500)}\n\n"
        f"Table 2. Costs\n\n{table(60)}\n\n# Three\n\n- item a\n- item b\n\ntail words"
    )
    chunks = structured([(1, page)], cap=100)
    in_chunks = Counter(w for c in chunks for w in c.text.split())
    in_page = Counter(page.split())
    assert all(in_chunks[w] >= n for w, n in in_page.items())  # every word is there


def test_the_token_count_of_a_chunk_is_the_real_count_of_its_text() -> None:
    chunks = structured([(1, f"# H\n\n{words(0, 77)}\n\n{table(6)}")])
    assert all(c.token_count == len(WordEncoder().encode(c.text)) for c in chunks)


def test_pages_without_text_give_no_chunks() -> None:
    assert structured([(1, ""), (2, "  \n \n")]) == [] and structured([]) == []


def test_a_limit_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        structured([(1, "text")], cap=0)


def test_fixed_chunks_have_no_section_and_structured_chunks_can_be_swapped_in() -> None:
    from src.ingestion.chunking import Chunker, chunk_pages

    fixed = chunk_pages([(1, words(0, 30))], WordEncoder())
    assert fixed[0].section == ()
    chunker: Chunker = chunk_pages  # the same call shape: (pages, encoder)
    assert chunker([(1, words(0, 5))], WordEncoder())[0].pages == (1,)


# --- children: small pieces of a page ----------------------------------------------------------


def children(pages, size=250, min_last=50):
    from src.ingestion.chunking import chunk_children

    return chunk_children(pages, WordEncoder(), size, min_last)


def test_a_page_is_cut_into_windows_of_the_child_size() -> None:
    chunks = children([(4, words(0, 600))])
    assert [c.token_count for c in chunks] == [250, 250, 100]
    assert [c.text for c in chunks] == [words(0, 250), words(250, 250), words(500, 100)]
    assert all(c.pages == (4,) for c in chunks)  # a child has exactly one page


def test_a_last_window_under_the_minimum_is_joined_to_the_one_before() -> None:
    chunks = children([(1, words(0, 520))])  # 250, 250 and a last window of 20
    assert [c.token_count for c in chunks] == [250, 270]
    assert children([(1, words(0, 549))])[-1].token_count == 299  # the longest a child can be
    assert [c.token_count for c in children([(1, words(0, 550))])] == [250, 250, 50]  # 50 stays


def test_a_page_shorter_than_a_child_is_one_child_even_if_very_short() -> None:
    assert [c.token_count for c in children([(1, words(0, 120))])] == [120]
    assert [c.token_count for c in children([(1, words(0, 3))])] == [3]


def test_children_never_cross_a_page_and_have_no_overlap() -> None:
    chunks = children([(1, words(0, 300)), (2, words(300, 300))])
    assert [(c.pages, c.token_count) for c in chunks] == [
        ((1,), 250), ((1,), 50), ((2,), 250), ((2,), 50)]  # fmt: skip
    assert chunks[1].text == words(250, 50) and chunks[2].text == words(300, 250)


def test_pages_without_text_give_no_children_and_numbers_come_from_the_input() -> None:
    chunks = children([(3, ""), (9, words(0, 40)), (12, "   \n ")])
    assert [(c.index, c.pages) for c in chunks] == [(0, (9,))]


def test_every_word_of_a_page_is_in_exactly_one_child() -> None:
    chunks = children([(1, words(0, 777)), (2, words(777, 130))])
    assert " ".join(c.text for c in chunks) == words(0, 907)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_a_child_size_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        children([(1, "x")], size=0)


# --- fenced code blocks ------------------------------------------------------------------------

CODE = "```python\n# a comment, not a heading\n| not | a table |\n\nprint('x')\n```"


def test_a_hash_line_inside_a_code_fence_is_not_a_heading() -> None:
    chunks = structured([(1, f"# Real title\n\nIntro words here.\n\n{CODE}\n\nAfter the code.")])
    assert len(chunks) == 1
    assert chunks[0].section == ("Real title",)  # no "a comment, not a heading" in the path
    assert "# a comment, not a heading" in chunks[0].text


def test_a_code_fence_is_kept_exactly_as_written_including_its_blank_line() -> None:
    chunks = structured([(1, f"Before.\n\n{CODE}\n\nAfter.")])
    assert CODE in chunks[0].text


def test_table_looking_lines_inside_a_fence_are_not_a_table() -> None:
    from src.ingestion.chunking import chunk_structured_with_stats

    _, stats = chunk_structured_with_stats([(1, CODE)], WordEncoder(), 800)
    assert stats.tables == 0 and stats.headings == 0


def test_a_tilde_fence_works_and_a_longer_fence_needs_an_equally_long_closing_one() -> None:
    text = "~~~\n# inside\n~~~\n\n## Real heading\n\nBody words."
    chunks = structured([(1, text)], cap=6)
    assert [c.section for c in chunks] == [(), ("Real heading",)]

    longer = "````\n# inside\n```\n# still inside\n````\n\n## After\n\nBody."
    chunks = structured([(1, longer)])
    assert "# still inside" in chunks[0].text and chunks[-1].section == ("After",)


def test_an_unclosed_fence_runs_to_the_end_of_the_page() -> None:
    chunks = structured([(1, "Intro.\n\n```\n# not a heading\nmore\n\n## nor this")])
    assert all(c.section == () for c in chunks)
    assert "## nor this" in chunks[-1].text
