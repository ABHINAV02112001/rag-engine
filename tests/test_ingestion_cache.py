import dataclasses
import hashlib
import json
import pickle
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import sessionmaker

from src.common.models import EMBEDDING_DIMENSIONS, EmbeddingCacheEntry
from src.common.types import PageText, ParsedDocument
from src.ingestion.cache import (
    CachedParser,
    EmbeddingCache,
    ParseCache,
    embed_with_cache,
    file_sha256,
    text_sha256,
)
from src.ingestion.embedder import EmbeddingError, EmbeddingResult
from src.ingestion.parsers import read_document

DOCUMENT = ParsedDocument(
    pages=[
        PageText(
            page=1,
            text="First page, with £ and 日本語 and a ligature ﬁ.",
            left_out="Running header 12",
            hidden_characters=41,
        ),
        PageText(page=2, text="", error="KeyError"),
        PageText(page=3, text="Third page\nwith a line break and a NUL \x00 inside."),
    ],
    encrypted=True,
    hidden={"white": 2, "tiny": 1},
    unscanned=3,
    kept={"white_on_paint": 4},
)


class CountingParser:
    """A parser that counts how often it really runs."""

    def __init__(self, name: str = "counting 1.0") -> None:
        self.name = name
        self.calls = 0

    def parse(self, path: Path) -> ParsedDocument:
        self.calls += 1
        return DOCUMENT


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "a.pdf"
    path.write_bytes(b"pretend this is a PDF")
    return path


@pytest.fixture
def cache(tmp_path: Path) -> ParseCache:
    return ParseCache(tmp_path / "cache")


# --- the cache itself ------------------------------------------------------------------------


def test_an_entry_comes_back_exactly_as_it_was_saved(cache: ParseCache) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=12.5)
    entry = cache.get("abc", "p 1")
    assert entry is not None
    assert entry.document == DOCUMENT  # text, page numbers, errors, the NUL, encrypted flag
    assert entry.seconds == 12.5


def test_the_saved_document_uses_every_field() -> None:
    # So that the test above also fails for a field added later and forgotten by the cache.
    page_one = DOCUMENT.pages[0]
    for item in (DOCUMENT, page_one):
        for field in dataclasses.fields(item):
            if field.name != "error":  # page 2 has the error
                assert getattr(item, field.name), field.name
    assert DOCUMENT.pages[1].error


def test_a_cached_read_reports_the_same_hidden_text_as_the_first(
    pdf: Path, cache: ParseCache
) -> None:
    parser = CountingParser("pypdf 1.0 reader 2")
    first = read_document(CachedParser(parser, cache), pdf).report
    second = read_document(CachedParser(parser, cache), pdf).report
    assert parser.calls == 1  # the second one came from the cache
    assert first.characters_removed == 41 + 1  # the hidden text, and the NUL on page 3
    assert second == first


@pytest.mark.parametrize(
    ("name", "is_used"), [("pypdf 1.0 reader 2", False), ("docling 1.0", True)]
)
def test_an_entry_without_counts_is_used_only_for_a_parser_that_counts_nothing(
    cache: ParseCache, name: str, is_used: bool
) -> None:
    cache.put("abc", name, DOCUMENT, seconds=1)
    path = cache.path_for("abc", name)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["format"] = 2  # the layout before the counts were saved
    for key in ("hidden", "unscanned", "kept"):
        del raw[key]
    for page in raw["pages"]:
        del page["hidden_characters"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    entry = cache.get("abc", name)
    assert (entry is not None) == is_used
    if entry is not None:
        assert [p.text for p in entry.document.pages] == [p.text for p in DOCUMENT.pages]
        assert [p.hidden_characters for p in entry.document.pages] == [0, 0, 0]


def test_left_out_text_is_saved_with_each_page(cache: ParseCache) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    pages = cache.get("abc", "p 1").document.pages  # type: ignore[union-attr]
    assert [p.left_out for p in pages] == ["Running header 12", "", ""]


def test_nothing_is_found_in_an_empty_cache(cache: ParseCache) -> None:
    assert cache.get("abc", "p 1") is None


def test_the_parser_name_is_part_of_the_key(cache: ParseCache) -> None:
    cache.put("abc", "docling 2.154.0 ocr=off", DOCUMENT, seconds=1)
    assert cache.get("abc", "docling 2.155.0 ocr=off") is None  # a new version: parse again
    assert cache.get("abc", "docling 2.154.0 ocr=on") is None  # a changed setting: parse again
    assert cache.get("abc", "docling 2.154.0 ocr=off") is not None


def test_the_file_hash_is_part_of_the_key(cache: ParseCache) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    assert cache.get("abd", "p 1") is None


def test_an_entry_that_cannot_be_read_counts_as_missing(cache: ParseCache) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    cache.path_for("abc", "p 1").write_text("{ this is not json", encoding="utf-8")
    assert cache.get("abc", "p 1") is None


@pytest.mark.parametrize(
    "damage",
    [
        lambda raw: raw.replace('"format": 3', '"format": 4'),  # an unknown layout
        lambda raw: raw.replace('"format": 3', '"format": 1'),  # an entry from before left_out
        lambda raw: raw.replace('"parser": "p 1"', '"parser": "other"'),  # filed under a wrong name
        lambda raw: raw.replace('"file_sha256": "abc"', '"file_sha256": "xyz"'),
        lambda raw: raw.replace('"pages"', '"leaves"'),  # a missing field
        lambda raw: raw.replace('"seconds": 1', '"seconds": "slow"'),  # a wrong type
    ],
)
def test_an_entry_that_does_not_match_its_name_counts_as_missing(cache: ParseCache, damage) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    path = cache.path_for("abc", "p 1")
    damaged = damage(path.read_text(encoding="utf-8"))
    assert damaged != path.read_text(encoding="utf-8")  # the test really changed something
    path.write_text(damaged, encoding="utf-8")
    assert cache.get("abc", "p 1") is None


def test_saving_again_replaces_the_entry_and_leaves_no_temporary_file(cache: ParseCache) -> None:
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    newer = ParsedDocument(pages=[PageText(page=1, text="newer")])
    cache.put("abc", "p 1", newer, seconds=2)
    assert cache.get("abc", "p 1").document == newer  # type: ignore[union-attr]
    assert [p.suffix for p in cache.root.iterdir()] == [".json"]


def test_the_cache_folder_is_created_when_needed(tmp_path: Path) -> None:
    cache = ParseCache(tmp_path / "does" / "not" / "exist")
    cache.put("abc", "p 1", DOCUMENT, seconds=1)
    assert cache.get("abc", "p 1") is not None


def test_a_failed_save_leaves_no_half_written_entry(
    cache: ParseCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.ingestion.cache as cache_module

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(cache_module.os, "replace", fail)
    with pytest.raises(OSError):
        cache.put("abc", "p 1", DOCUMENT, seconds=1)
    assert cache.get("abc", "p 1") is None
    assert list(cache.root.iterdir()) == []  # the temporary file is gone too


# --- the file hash ---------------------------------------------------------------------------


def test_the_file_hash_is_the_sha256_of_the_bytes(pdf: Path) -> None:
    import hashlib

    assert file_sha256(pdf) == hashlib.sha256(b"pretend this is a PDF").hexdigest()


def test_a_big_file_is_hashed_in_blocks(tmp_path: Path) -> None:
    import hashlib

    data = b"x" * (3 * (1 << 20) + 17)  # more than three blocks
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    assert file_sha256(path) == hashlib.sha256(data).hexdigest()


# --- the cached parser -----------------------------------------------------------------------


def test_the_second_parse_of_a_file_comes_from_the_cache(pdf: Path, cache: ParseCache) -> None:
    inner = CountingParser()
    parser = CachedParser(inner, cache)
    first, first_seconds, first_cached = parser.parse_timed(pdf)
    second, second_seconds, second_cached = parser.parse_timed(pdf)
    assert (first_cached, second_cached) == (False, True)
    assert inner.calls == 1
    assert first == second == DOCUMENT
    assert second_seconds == first_seconds  # the original parse time, not the cache read


def test_a_new_cached_parser_object_still_finds_the_entry(pdf: Path, cache: ParseCache) -> None:
    """The point of a cache on disk: it survives a restart."""
    CachedParser(CountingParser(), cache).parse(pdf)
    second_inner = CountingParser()
    assert CachedParser(second_inner, cache).parse(pdf) == DOCUMENT
    assert second_inner.calls == 0


def test_a_changed_file_is_parsed_again(pdf: Path, cache: ParseCache) -> None:
    inner = CountingParser()
    parser = CachedParser(inner, cache)
    parser.parse(pdf)
    pdf.write_bytes(b"the file was edited")
    parser.parse(pdf)
    assert inner.calls == 2


def test_the_same_content_under_another_name_is_a_hit(
    pdf: Path, tmp_path: Path, cache: ParseCache
) -> None:
    inner = CountingParser()
    parser = CachedParser(inner, cache)
    parser.parse(pdf)
    copy = tmp_path / "renamed.pdf"
    copy.write_bytes(pdf.read_bytes())
    parser.parse(copy)
    assert inner.calls == 1


def test_a_different_parser_version_is_parsed_again(pdf: Path, cache: ParseCache) -> None:
    old, new = CountingParser("counting 1.0"), CountingParser("counting 2.0")
    CachedParser(old, cache).parse(pdf)
    CachedParser(new, cache).parse(pdf)
    assert (old.calls, new.calls) == (1, 1)


def test_a_cached_parser_has_the_name_of_the_parser_it_wraps(cache: ParseCache) -> None:
    assert CachedParser(CountingParser("counting 1.0"), cache).name == "counting 1.0"


def test_a_parser_error_is_not_cached(pdf: Path, cache: ParseCache) -> None:
    class Flaky:
        name = "flaky 1.0"
        calls = 0

        def parse(self, path: Path) -> ParsedDocument:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("could not read")
            return DOCUMENT

    parser = CachedParser(Flaky(), cache)
    with pytest.raises(RuntimeError):
        parser.parse(pdf)
    assert list(cache.root.glob("*.json")) == []  # nothing was saved for the failure
    assert parser.parse(pdf) == DOCUMENT  # and the next try parses again


def test_a_missing_file_raises_before_any_parsing(tmp_path: Path, cache: ParseCache) -> None:
    inner = CountingParser()
    with pytest.raises(FileNotFoundError):
        CachedParser(inner, cache).parse(tmp_path / "gone.pdf")
    assert inner.calls == 0


def test_a_cached_parser_can_be_sent_to_a_worker_process(cache: ParseCache) -> None:
    parser = CachedParser(CountingParser(), cache)
    copy = pickle.loads(pickle.dumps(parser))  # what a process pool does
    assert copy.name == parser.name and copy.cache.root == parser.cache.root


# --- the embedding cache -----------------------------------------------------------------------

MODEL = "model-a"


def vector_for(text_: str) -> list[float]:
    """A vector that depends only on the text, so a wrong vector can always be spotted."""
    v = [0.0] * EMBEDDING_DIMENSIONS
    v[int(hashlib.sha256(text_.encode()).hexdigest(), 16) % EMBEDDING_DIMENSIONS] = 1.0
    return v


class FakeEmbedder:
    """Embeds without a network. Billed tokens are the number of words."""

    def __init__(self, model: str = MODEL, fail_on_request: int | None = None) -> None:
        self.model = model
        self.fail_on_request = fail_on_request
        self.requests: list[list[str]] = []

    @property
    def sent(self) -> list[str]:
        return [t for request in self.requests for t in request]

    def embed_batch(self, texts) -> EmbeddingResult:
        self.requests.append(list(texts))
        if self.fail_on_request == len(self.requests):
            raise EmbeddingError("embedding request failed: APIError (status 500)")
        return EmbeddingResult(
            vectors=[vector_for(t) for t in texts],
            billed_tokens=sum(len(t.split()) for t in texts),
        )


@pytest.fixture
def ecache(engine) -> EmbeddingCache:
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE embedding_cache"))
    return EmbeddingCache(sessionmaker(engine, expire_on_commit=False))


def counts_of(texts: list[str]) -> list[int]:
    return [len(t.split()) for t in texts]


def embed(ecache, embedder, texts, workspace="w1", **kwargs):
    return embed_with_cache(embedder, ecache, workspace, MODEL, texts, counts_of(texts), **kwargs)


def cache_rows(ecache: EmbeddingCache) -> int:
    with ecache.session_factory() as session:
        return session.scalar(select(func.count()).select_from(EmbeddingCacheEntry))


def test_the_text_hash_is_of_the_exact_text() -> None:
    assert text_sha256("a b") == hashlib.sha256(b"a b").hexdigest()
    assert text_sha256("a b") != text_sha256("a  b")  # not normalised: it must be what is sent
    assert text_sha256("a b") != text_sha256("a b ")
    assert text_sha256("é") == hashlib.sha256("é".encode()).hexdigest()


def test_the_second_time_the_same_texts_are_free(ecache) -> None:
    first = embed(ecache, FakeEmbedder(), ["one two", "three"])
    assert first.billed_tokens == 3 and first.reused_chunks == 0

    again = FakeEmbedder()
    second = embed(ecache, again, ["one two", "three"])
    assert again.requests == []
    assert second.billed_tokens == 0 and second.reused_chunks == 2 and second.saved_tokens == 3
    assert [list(v) for v in second.vectors] == [vector_for("one two"), vector_for("three")]


def test_the_same_text_with_a_different_model_does_not_hit_the_cache(ecache) -> None:
    embed(ecache, FakeEmbedder(model="model-a"), ["same text here"])
    other = FakeEmbedder(model="model-b")
    result = embed_with_cache(other, ecache, "w1", "model-b", ["same text here"], [3])
    assert other.sent == ["same text here"]  # the embedder was called: a miss
    assert result.reused_chunks == 0 and result.billed_tokens == 3
    assert cache_rows(ecache) == 2  # one row per model for the same text

    # and each model still finds its own row
    again = FakeEmbedder(model="model-a")
    assert embed(ecache, again, ["same text here"]).reused_chunks == 1
    assert again.requests == []


def test_the_same_text_in_another_workspace_does_not_hit_the_cache(ecache) -> None:
    embed(ecache, FakeEmbedder(), ["shared words"], workspace="w1")
    other = FakeEmbedder()
    result = embed(ecache, other, ["shared words"], workspace="w2")
    assert other.sent == ["shared words"] and result.reused_chunks == 0
    assert cache_rows(ecache) == 2


def test_one_changed_character_is_a_miss(ecache) -> None:
    embed(ecache, FakeEmbedder(), ["revenue grew 5 percent"])
    other = FakeEmbedder()
    embed(ecache, other, ["revenue grew 6 percent"])
    assert other.sent == ["revenue grew 6 percent"]


def test_hits_and_misses_mixed_keep_every_vector_on_its_own_text(ecache) -> None:
    texts = [f"text number {i}" for i in range(9)]
    embed(ecache, FakeEmbedder(), [texts[1], texts[4], texts[5], texts[8]])  # warm some

    embedder = FakeEmbedder()
    result = embed(ecache, embedder, texts)
    assert embedder.sent == [texts[i] for i in (0, 2, 3, 6, 7)]  # only the misses, in order
    assert len(result.vectors) == 9
    for text_, vector in zip(texts, result.vectors, strict=True):
        assert list(vector) == vector_for(text_)  # position i holds the vector of texts[i]
    assert result.reused_chunks == 4 and result.billed_tokens == 15


def test_a_text_that_repeats_is_sent_once(ecache) -> None:
    texts = ["boiler plate", "other words", "boiler plate", "boiler plate"]
    embedder = FakeEmbedder()
    result = embed(ecache, embedder, texts)
    assert embedder.sent == ["boiler plate", "other words"]
    assert [list(v) for v in result.vectors] == [vector_for(t) for t in texts]
    assert result.billed_tokens == 4 and result.reused_chunks == 2 and result.saved_tokens == 4


# 25 texts of 8,000 tokens: the 100,000 token limit makes three requests of 12, 12 and 1 texts.
BIG_TEXTS = [f"chunk {i}" for i in range(25)]
BIG_COUNTS = [8_000] * 25


def embed_big(ecache, embedder, **kwargs):
    return embed_with_cache(embedder, ecache, "w1", MODEL, BIG_TEXTS, BIG_COUNTS, **kwargs)


def test_a_failure_part_way_keeps_what_was_already_paid_for(ecache) -> None:
    broken = FakeEmbedder(fail_on_request=2)
    with pytest.raises(EmbeddingError) as raised:
        embed_big(ecache, broken)
    assert raised.value.billed_tokens == 24  # request 1 was charged: 12 texts of 2 words
    assert cache_rows(ecache) == 12

    rerun = FakeEmbedder()
    result = embed_big(ecache, rerun)
    assert rerun.sent == BIG_TEXTS[12:]  # request 1 is not paid for again
    assert result.reused_chunks == 12 and result.billed_tokens == 26
    assert [list(v) for v in result.vectors] == [vector_for(t) for t in BIG_TEXTS]


class Stop(Exception):
    pass


def test_a_cost_cap_stop_part_way_keeps_what_was_already_paid_for(ecache) -> None:
    def guard(tokens: int) -> None:
        if tokens > 195_000:  # allows requests 1 and 2 (96,000 and 192,000), refuses the third
            raise Stop

    embedder = FakeEmbedder()
    with pytest.raises(Stop) as raised:
        embed_big(ecache, embedder, before_request=guard)
    assert raised.value.billed_tokens == 48 and len(embedder.requests) == 2
    assert cache_rows(ecache) == 24

    rerun = FakeEmbedder()
    embed_big(ecache, rerun)
    assert rerun.sent == BIG_TEXTS[24:]


def test_the_guard_counts_only_the_tokens_that_will_be_sent(ecache) -> None:
    embed(ecache, FakeEmbedder(), ["cached one", "cached two"])
    seen: list[int] = []
    texts = ["cached one", "brand new text", "cached two"]
    embed(ecache, FakeEmbedder(), texts, before_request=seen.append)
    assert seen == [3]  # only "brand new text"


def test_when_everything_is_cached_the_guard_is_never_called(ecache) -> None:
    texts = ["first chunk", "second chunk"]
    embed(ecache, FakeEmbedder(), texts)

    def guard(tokens: int) -> None:
        raise AssertionError("nothing is sent, so there is nothing to guard")

    embedder = FakeEmbedder()
    result = embed(ecache, embedder, texts, before_request=guard)
    assert embedder.requests == [] and result.billed_tokens == 0


def test_an_empty_text_is_refused_before_anything_is_spent_or_cached(ecache) -> None:
    embedder = FakeEmbedder()
    with pytest.raises(ValueError):
        embed(ecache, embedder, ["fine text", "  "])
    assert embedder.requests == [] and cache_rows(ecache) == 0


def test_an_embedder_for_another_model_is_refused(ecache) -> None:
    embedder = FakeEmbedder(model="model-b")
    with pytest.raises(ValueError):  # its vectors must never be filed under model-a
        embed_with_cache(embedder, ecache, "w1", "model-a", ["some text"], [2])
    assert embedder.requests == [] and cache_rows(ecache) == 0


def test_storing_the_same_key_twice_keeps_the_first_vector(ecache) -> None:
    key = text_sha256("same text")
    first, second = vector_for("one"), vector_for("two")
    ecache.store("w1", MODEL, [(key, first, 2)])
    ecache.store("w1", MODEL, [(key, second, 2)])  # a second run wrote it too: no error
    found = ecache.lookup("w1", MODEL, [key])
    assert list(found[key][0]) == first and cache_rows(ecache) == 1


def test_a_cache_that_cannot_be_written_does_not_stop_the_run(ecache, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("SECRET-DETAIL the database said no")

    monkeypatch.setattr(ecache, "store", broken)
    result = embed(ecache, FakeEmbedder(), ["some words", "more words"])
    assert result.cache_write_failures == 1  # one request, one failed write
    assert [list(v) for v in result.vectors] == [vector_for("some words"), vector_for("more words")]


def test_a_cache_that_cannot_be_read_fails_before_anything_is_spent(ecache, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("the table is missing")

    monkeypatch.setattr(ecache, "lookup", broken)
    embedder = FakeEmbedder()
    with pytest.raises(RuntimeError):
        embed(ecache, embedder, ["some words"])
    assert embedder.requests == []


def test_the_plan_counts_reuse_without_sending_or_writing_anything(ecache) -> None:
    embed(ecache, FakeEmbedder(), ["known words"])
    texts = ["known words", "new words", "new words"]
    plan = ecache.plan("w1", MODEL, texts, counts_of(texts))
    assert (plan.reused_chunks, plan.saved_tokens) == (2, 4)
    assert cache_rows(ecache) == 1


def test_lookups_are_filtered_by_workspace_and_model_in_code(ecache) -> None:
    key = text_sha256("x y")
    ecache.store("w1", MODEL, [(key, vector_for("x y"), 2)])
    assert key in ecache.lookup("w1", MODEL, [key])
    assert ecache.lookup("w2", MODEL, [key]) == {}
    assert ecache.lookup("w1", "model-b", [key]) == {}
    assert ecache.lookup("w1", MODEL, []) == {}


def test_a_big_lookup_is_split_into_several_queries(ecache) -> None:
    texts = [f"word{i} filler" for i in range(2500)]
    ecache.store("w1", MODEL, [(text_sha256(t), vector_for("v"), 2) for t in texts])
    found = ecache.lookup("w1", MODEL, [text_sha256(t) for t in texts])
    assert len(found) == 2500
