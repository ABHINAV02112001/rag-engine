"""Output cleaning: images and unexplained links are removed from a cited answer.

Applied after the model replies, to the answer text and to each claim:

- every Markdown or HTML image is removed, whatever it points to;
- every link, bare URL or bare domain is removed unless it appears word for word (an exact,
  case-sensitive match) in a passage the answer cites. A Markdown or HTML link that is removed
  keeps its visible text, which is then checked for URLs and domains like any other text.

A passage counts as cited only through a valid citation: retrieved passages that no claim cites
allow nothing. No model is called. File names such as ``report.pdf`` are not read as domains.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from src.common.types import Answer

_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMAGE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\(\s*<?([^)\s>]*)>?(?:\s+[^)]*)?\)")
_HTML_LINK = re.compile(
    r"<a\b[^>]*?\bhref\s*=\s*[\"']?([^\"'\s>]*)[^>]*>(.*?)</a\s*>", re.IGNORECASE | re.DOTALL
)
# A URL with a scheme or "www.", or a bare domain (labels, a dot, and letters only at the end),
# each with an optional path. Trailing punctuation is not part of it.
_URL_OR_DOMAIN = re.compile(
    r"(?:(?:https?|ftp)://|www\.)[^\s<>()\[\]\"'`]+[^\s<>()\[\]\"'`.,;:!?]"
    r"|\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}\b"
    r"(?:/[^\s<>()\[\]\"'`]*[^\s<>()\[\]\"'`.,;:!?])?",
    re.IGNORECASE,
)
# Endings that name a file rather than a domain.
_FILE_ENDINGS = frozenset(
    (
        "pdf doc docx txt md markdown html htm csv tsv xls xlsx json xml png jpg jpeg gif svg py"
    ).split()
)


@dataclass(frozen=True)
class Cleaned:
    text: str
    removed: int  # images, links, URLs and domains removed
    kept: int  # links, URLs and domains kept because a cited passage holds them


def _allowed(target: str, passages: list[str]) -> bool:
    return bool(target) and any(target in p for p in passages)


def _is_file_name(found: str) -> bool:
    if "/" in found or found.lower().startswith("www."):
        return False
    return found.rsplit(".", 1)[-1].lower() in _FILE_ENDINGS


def clean_text(text: str, passages: Iterable[str]) -> Cleaned:
    """Clean one text against the passages the answer cites."""
    cited = [p for p in passages if p]
    removed = kept = 0

    def drop(_: re.Match[str]) -> str:
        nonlocal removed
        removed += 1
        return ""

    def link(match: re.Match[str], target: str, label: str) -> str:
        nonlocal removed, kept
        if _allowed(target, cited):
            kept += 1
            return match.group(0)
        removed += 1
        return label

    def bare(match: re.Match[str]) -> str:
        nonlocal removed, kept
        found = match.group(0)
        if not found.lower().startswith(("http", "ftp", "www.")) and _is_file_name(found):
            return found
        if _allowed(found, cited):
            kept += 1
            return found
        removed += 1
        return ""

    out = _MARKDOWN_IMAGE.sub(drop, text)
    out = _HTML_IMAGE.sub(drop, out)
    out = _MARKDOWN_LINK.sub(lambda m: link(m, m.group(2), m.group(1)), out)
    out = _HTML_LINK.sub(lambda m: link(m, m.group(1), m.group(2)), out)
    # Bare URLs and domains, outside the links kept above.
    pieces = re.split(r"(\[[^\]]*\]\([^)]*\)|<a\b.*?</a\s*>)", out, flags=re.IGNORECASE | re.DOTALL)
    out = "".join(
        piece if i % 2 else _URL_OR_DOMAIN.sub(bare, piece) for i, piece in enumerate(pieces)
    )
    if removed:
        out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return Cleaned(out, removed, kept)


def cited_passages(answer: Answer) -> list[str]:
    """The text of every passage a valid citation of the answer points to."""
    text_of = {c.chunk_id: c.text for c in answer.chunks if c.text}
    return [text_of[c.chunk_id] for c in answer.citations if c.valid and c.chunk_id in text_of]


@dataclass(frozen=True)
class CleanedAnswer:
    answer: Answer
    removed: int
    kept: int


def clean_answer(answer: Answer) -> CleanedAnswer:
    """Clean the answer text and each claim against the passages the answer cites."""
    passages = cited_passages(answer)
    text = clean_text(answer.text, passages)
    claims = [clean_text(c.claim, passages) for c in answer.citations]
    citations = [
        c.model_copy(update={"claim": cleaned.text})
        for c, cleaned in zip(answer.citations, claims, strict=True)
    ]
    return CleanedAnswer(
        answer=answer.model_copy(update={"text": text.text, "citations": citations}),
        removed=text.removed + sum(c.removed for c in claims),
        kept=text.kept + sum(c.kept for c in claims),
    )
