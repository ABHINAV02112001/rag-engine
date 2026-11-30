import pickle
from pathlib import Path

import pytest

from src.common.types import PageText, ParsedDocument
from src.ingestion.cache import CachedParser, ParseCache, file_sha256

DOCUMENT = ParsedDocument(
    pages=[
        PageText(
            page=1,
            text="First page, with £ and 日本語 and a ligature ﬁ.",
            left_out="Running header 12",
        ),
        PageText(page=2, text="", error="KeyError"),
        PageText(page=3, text="Third page\nwith a line break and a NUL \x00 inside."),
    ],
    encrypted=True,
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
        lambda raw: raw.replace('"format": 2', '"format": 3'),  # an unknown layout
        lambda raw: raw.replace('"format": 2', '"format": 1'),  # an entry from before left_out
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
