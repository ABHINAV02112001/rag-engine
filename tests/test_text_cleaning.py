import pytest

from src.common.text import remove_nul_characters
from src.ingestion.ingest import storable_problem


def test_a_nul_is_removed_and_nothing_else_changes() -> None:
    assert remove_nul_characters("a\x00b") == "ab"


def test_every_nul_is_removed() -> None:
    assert remove_nul_characters("\x00x\x00\x00y\x00") == "xy"


def test_text_without_a_nul_comes_back_unchanged() -> None:
    text = "An ordinary sentence with £, a ligature ﬁ and 日本語."
    assert remove_nul_characters(text) is text  # the same object: nothing was copied


def test_empty_text_and_text_of_only_nuls() -> None:
    assert remove_nul_characters("") == ""
    assert remove_nul_characters("\x00\x00\x00") == ""


def test_other_control_characters_are_left_alone() -> None:
    assert remove_nul_characters("tab\there\nline\x01one\x0b") == "tab\there\nline\x01one\x0b"


def test_words_that_lost_a_ligature_are_joined_not_repaired() -> None:
    # The known limitation: removal glues the pieces, it does not restore the missing "ti".
    assert remove_nul_characters("effec\x00ve") == "effecve"
    assert remove_nul_characters("wri\x00ng") == "wring"


def test_whitespace_around_a_removed_checkbox_symbol_is_kept() -> None:
    assert remove_nul_characters("Yes x No \x00\nIndicate") == "Yes x No \nIndicate"


def test_removing_nuls_twice_changes_nothing() -> None:
    once = remove_nul_characters("a\x00b\x00c")
    assert remove_nul_characters(once) == once


@pytest.mark.parametrize("text", ["a\x00b", "\x00", "x" * 1000 + "\x00" + "y" * 1000])
def test_cleaned_text_can_be_stored(text: str) -> None:
    assert storable_problem(text) == "NUL character"  # before cleaning, it could not be
    assert storable_problem(remove_nul_characters(text)) is None  # after cleaning, it can
