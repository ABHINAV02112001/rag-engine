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
