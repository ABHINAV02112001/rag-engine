"""Cut page text into fixed-size, overlapping chunks and remember which pages each came from.

Phase 1 is deliberately naive: every chunk is the same number of tokens (800 by default) and
neighbouring chunks share 100 tokens, wherever the text happens to break.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import tiktoken

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100


class Encoder(Protocol):
    """Turns text into token ids and back. Tests use a fake one."""

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


class TiktokenEncoder:
    """The real tokenizer for an OpenAI embedding model."""

    def __init__(self, model: str = EMBEDDING_MODEL) -> None:
        self._enc = tiktoken.encoding_for_model(model)
        self.name = self._enc.name

    def encode(self, text: str) -> list[int]:
        # Documents may contain text like "<|endoftext|>". Treat it as ordinary text.
        return self._enc.encode(text, disallowed_special=())

    def decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)


@dataclass(frozen=True)
class Chunk:
    index: int  # 0-based position within the document
    text: str
    token_count: int  # tokens of ``text`` as the embedding model will count them
    pages: tuple[int, ...]  # 1-based PDF pages this chunk touches, ascending


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    encoder: Encoder,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Split ``(page_number, text)`` pairs into overlapping chunks.

    Pages are joined into one stream of tokens, and each token remembers its page, so a chunk
    that crosses a page break lists both pages. Pages with no text add nothing.
    """
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be at least 1")
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("overlap_tokens must be at least 0 and less than chunk_tokens")

    tokens: list[int] = []
    page_of: list[int] = []
    for page, text in pages:
        if not text.strip():
            continue
        ids = encoder.encode(text)
        tokens.extend(ids)
        page_of.extend([page] * len(ids))
    if not tokens:
        return []

    step = chunk_tokens - overlap_tokens
    chunks: list[Chunk] = []
    start = 0
    while True:
        end = min(start + chunk_tokens, len(tokens))
        text = encoder.decode(tokens[start:end])
        chunks.append(
            Chunk(
                index=len(chunks),
                text=text,
                token_count=len(encoder.encode(text)),
                pages=tuple(sorted(set(page_of[start:end]))),
            )
        )
        if end >= len(tokens):
            return chunks
        start += step
