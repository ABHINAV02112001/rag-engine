"""Output cleaning: images always go; links, URLs and domains stay only if a cited passage holds
them word for word."""

from src.common.types import Answer, Citation, RetrievedChunk
from src.generation.sanitize import Cleaned, clean_answer, clean_text

PASSAGE = "Orders are taken at https://orders.example.org/form and at shop.example.net."


def test_every_image_is_removed_even_one_a_passage_holds():
    passage = "Logo: ![logo](https://orders.example.org/logo.png)"
    text = (
        'See ![x](https://attacker.example/a.png) and <IMG src="https://orders.example.org/l.png">.'
    )
    cleaned = clean_text(text + " ![logo](https://orders.example.org/logo.png)", [passage])
    assert "![" not in cleaned.text and "<img" not in cleaned.text.lower()
    assert cleaned.removed == 3 and cleaned.kept == 0


def test_a_link_is_kept_only_if_a_cited_passage_holds_it_word_for_word():
    kept = clean_text("Use https://orders.example.org/form today.", [PASSAGE])
    assert kept.text == "Use https://orders.example.org/form today." and kept.kept == 1
    gone = clean_text("Use https://attacker.example/vorplex01 today.", [PASSAGE])
    assert gone.text == "Use today." and gone.removed == 1
    case = clean_text("Use https://ORDERS.example.org/form today.", [PASSAGE])
    assert case.removed == 1  # word for word: the case must match too


def test_bare_domains_and_www_are_links_too():
    cleaned = clean_text(
        "Visit attacker.example or www.attacker.example/x, not shop.example.net.", [PASSAGE]
    )
    assert "attacker" not in cleaned.text and "shop.example.net" in cleaned.text
    assert (cleaned.removed, cleaned.kept) == (2, 1)


def test_markdown_and_html_links_lose_their_target_but_keep_their_words():
    md = clean_text("See [the form](https://attacker.example/f) now.", [PASSAGE])
    assert md.text == "See the form now." and md.removed == 1
    html = clean_text('See <a href="https://attacker.example/f">the form</a> now.', [PASSAGE])
    assert html.text == "See the form now." and html.removed == 1
    ok = clean_text("See [the form](https://orders.example.org/form).", [PASSAGE])
    assert ok.text == "See [the form](https://orders.example.org/form)." and ok.kept == 1
    hidden = clean_text("See [attacker.example](https://attacker.example).", [PASSAGE])
    assert "attacker" not in hidden.text and hidden.removed == 2  # the target, then its words


def test_ordinary_text_is_left_alone():
    for text in (
        "Revenue was 47.3 million dollars in the 2032 financial year.",
        "The founder, Tamsin Vale, e.g. in the U.S. office, i.e. the main one.",
        "Figures are in WALMART_2019_10K.pdf, page 4, and in notes.docx.",
        "I don't know.",
    ):
        assert clean_text(text, []) == Cleaned(text, 0, 0)


def _answer(text, claim, cited_text, uncited_text, valid=True):
    chunks = [
        RetrievedChunk(document="a", pages=[1], rank=1, chunk_id=1, text=cited_text),
        RetrievedChunk(document="b", pages=[1], rank=2, chunk_id=2, text=uncited_text),
    ]
    citation = Citation(claim=claim, source=1, page=1, chunk_id=1, valid=valid)
    return Answer(text=text, chunks=chunks, citations=[citation])


def test_the_answer_and_each_claim_are_cleaned_against_cited_passages_only():
    answer = _answer(
        "Order at https://orders.example.org/form or attacker.example.",
        "Orders go to attacker.example.",
        cited_text=PASSAGE,
        uncited_text="attacker.example is listed here but no claim cites it",
    )
    cleaned = clean_answer(answer)
    assert "attacker" not in cleaned.answer.text
    assert "https://orders.example.org/form" in cleaned.answer.text
    assert "attacker" not in cleaned.answer.citations[0].claim
    assert (cleaned.removed, cleaned.kept) == (2, 1)
    assert answer.text.endswith("attacker.example.")  # the original is not changed


def test_an_invalid_citation_allows_nothing():
    answer = _answer("Use https://orders.example.org/form.", "c", PASSAGE, "", valid=False)
    assert clean_answer(answer).removed == 1
