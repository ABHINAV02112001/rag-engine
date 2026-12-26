"""Cut page text into chunks and remember which pages each came from.

Three ways to cut:

  * ``chunk_pages`` (the baseline, deliberately naive): every chunk is the same number of tokens
    (800 by default) and neighbouring chunks share 100 tokens, wherever the text happens to break.
  * ``chunk_structured``: cuts along the structure of Markdown text, such as Docling's.
    A heading starts a new chunk, a table is kept whole, a fenced code block is kept as written,
    and every chunk records the path of headings it sits under. See its docstring for the rules.
  * ``chunk_children`` (parent/child): small pieces of a page, for searching. The page
    is their parent: it is what a model would read once a piece has been found.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import tiktoken

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100
CHILD_TOKENS = 250  # the size of a child piece of a page
CHILD_MIN_LAST_TOKENS = 50  # a shorter piece at the end of a page is joined to the one before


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
    # The headings this chunk sits under, outermost first, for example ("Item 7", "Liquidity").
    # Empty for fixed-size chunks, which know nothing about headings.
    section: tuple[str, ...] = ()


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


# --- structure-aware chunks ---------------------------------------------------------------------

# A short line directly above a table is taken as its caption and stays with it.
CAPTION_MAX_WORDS = 25
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^(`{3,}|~{3,})")  # opens (or closes) a fenced code block
_TABLE_SEPARATOR = re.compile(r"^\|[\s:|\-]+\|?$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LONGEST_LABEL = "(table, part 99 of 99)"  # budgeted for, so the real label always fits


@dataclass(frozen=True)
class _Block:
    kind: str  # "heading", "text" or "table"
    text: str  # exactly as it appears on the page (a table's text includes its caption)
    page: int
    level: int = 0  # headings: 1 for "#", 2 for "##" and so on
    title: str = ""  # headings: the words without the "#" marks
    caption: str = ""  # tables: the short line above the table, if there is one
    header: str = ""  # tables: the header row and the separator line under it
    rows: tuple[str, ...] = ()  # tables: the data rows


@dataclass
class StructureStats:
    """What the structure-aware chunker had to do, so a run can report it."""

    headings: int = 0
    tables: int = 0
    tables_split: int = 0  # tables over the size limit, cut between rows
    table_pieces: int = 0  # the chunks those tables became
    rows_split: int = 0  # single rows over the size limit, cut by tokens
    paragraphs_split: int = 0  # paragraphs over the size limit, cut at sentence ends


def _page_blocks(page: int, text: str) -> list[_Block]:
    """Headings, tables and paragraphs of one page of Markdown, in reading order."""
    blocks: list[_Block] = []
    paragraph: list[str] = []

    def end_paragraph() -> None:
        if paragraph:
            blocks.append(_Block("text", "\n".join(paragraph), page))
            paragraph.clear()

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        i += 1
        if not stripped:
            end_paragraph()
            continue
        fence = _FENCE.match(stripped)
        if fence:
            # A fenced code block is one block of text, kept exactly as written: a "#" line in
            # it is a comment, not a heading, and a "|" line is not a table. An unclosed fence
            # runs to the end of the page, as in Markdown itself.
            end_paragraph()
            code = [line]
            while i < len(lines):
                inner = lines[i].rstrip()
                i += 1
                code.append(inner)
                closing = inner.strip()
                if (
                    closing
                    and set(closing) == {fence.group(1)[0]}
                    and len(closing) >= len(fence.group(1))
                ):
                    break
            blocks.append(_Block("text", "\n".join(code), page))
            continue
        heading = _HEADING.match(stripped)
        if heading:
            end_paragraph()
            blocks.append(
                _Block(
                    "heading", stripped, page, level=len(heading.group(1)), title=heading.group(2)
                )
            )
            continue
        if stripped.startswith("|"):
            end_paragraph()
            table = [stripped]
            while i < len(lines) and lines[i].strip().startswith("|"):
                table.append(lines[i].strip())
                i += 1
            caption = ""
            previous = blocks[-1] if blocks else None
            if (
                previous is not None
                and previous.kind == "text"
                and "\n" not in previous.text
                and len(previous.text.split()) <= CAPTION_MAX_WORDS
            ):
                caption = blocks.pop().text
            header = table[:2] if len(table) > 1 and _TABLE_SEPARATOR.match(table[1]) else table[:1]
            body = table[len(header) :]
            text_of_table = "\n".join(([caption] if caption else []) + table)
            blocks.append(
                _Block(
                    "table",
                    text_of_table,
                    page,
                    caption=caption,
                    header="\n".join(header),
                    rows=tuple(body),
                )
            )
            continue
        paragraph.append(line)
    end_paragraph()
    return blocks


def _split_tokens(text: str, encoder: Encoder, size: int) -> list[str]:
    ids = encoder.encode(text)
    return [encoder.decode(ids[start : start + size]) for start in range(0, len(ids), size)]


def _split_text(text: str, encoder: Encoder, cap: int) -> list[str]:
    """Cut a paragraph that is over the limit at sentence ends (and, if a sentence alone is over
    the limit, by tokens)."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        candidate = f"{current} {sentence}" if current else sentence
        if len(encoder.encode(candidate)) <= cap:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        if len(encoder.encode(sentence)) <= cap:
            current = sentence
        else:
            pieces.extend(_split_tokens(sentence, encoder, cap))
    if current:
        pieces.append(current)
    return pieces


def _table_pieces(
    block: _Block, headings: str, encoder: Encoder, cap: int, stats: StructureStats
) -> list[tuple[str, bool]]:
    """The chunk texts a table becomes, and whether each one carries the pending ``headings``.

    A table that fits in one chunk stays whole. A larger one is cut between rows. Every piece
    starts with a label ("table, part 2 of 4"), the caption and the header row(s), all counted
    in the size limit. A single row that is too big on its own is cut by tokens.
    """

    def tokens(text: str) -> int:
        return len(encoder.encode(text))

    with_headings = "\n\n".join(x for x in (headings, block.text) if x)
    if tokens(with_headings) <= cap:
        return [(with_headings, True)]
    if tokens(block.text) <= cap:
        return [(headings, True), (block.text, False)] if headings else [(block.text, False)]

    stats.tables_split += 1
    top = "\n".join(x for x in (block.caption, block.header) if x)

    def piece(label: str, rows: Sequence[str]) -> str:
        return "\n".join(x for x in (label, top, *rows) if x)

    def fits(rows: Sequence[str]) -> bool:
        return tokens(piece(_LONGEST_LABEL, rows)) <= cap

    groups: list[list[str]] = []
    current: list[str] = []
    for row in block.rows:
        if fits([*current, row]):
            current.append(row)
            continue
        if current:
            groups.append(current)
            current = []
        if fits([row]):
            current = [row]
            continue
        stats.rows_split += 1
        # A caption and header that alone fill the limit cannot be honoured: one token a piece.
        room = max(cap - tokens(piece(_LONGEST_LABEL, [])) - 2, 1)
        groups.extend([part] for part in _split_tokens(row, encoder, room))
    if current:
        groups.append(current)
    texts = [piece(f"(table, part {k} of {len(groups)})", rows) for k, rows in enumerate(groups, 1)]
    stats.table_pieces += len(texts)
    return ([(headings, True)] if headings else []) + [(t, False) for t in texts]


def chunk_structured_with_stats(
    pages: Sequence[tuple[int, str]], encoder: Encoder, cap: int = CHUNK_TOKENS
) -> tuple[list[Chunk], StructureStats]:
    """Cut Markdown pages along their structure. Returns the chunks and what it had to do.

    The rules:
      * A heading always starts a new chunk. A heading with nothing under it yet (a heading
        followed by a heading) is carried into the next chunk, so no chunk is a bare heading.
      * Text under a heading is packed into chunks of at most ``cap`` tokens, cut between
        paragraphs. A paragraph over the limit is cut at sentence ends.
      * A table (a short caption line above it included) is never mixed with other text and
        never cut inside a row: it is one chunk, or, if over the limit, several (see
        ``_table_pieces``). A table that continues on the next page is two tables.
      * Every chunk records its pages and the path of headings above its text. The path is
        metadata: it is not added to the text that gets embedded.
    """
    if cap < 1:
        raise ValueError("cap must be at least 1")
    stats = StructureStats()
    blocks = [b for page, text in pages if text.strip() for b in _page_blocks(page, text)]
    chunks: list[Chunk] = []
    pending: list[_Block] = []  # headings and text waiting to become a chunk
    path: list[tuple[int, str]] = []  # the headings above the current position
    pending_path: tuple[str, ...] | None = None  # the path at the first text of the chunk

    def current_path() -> tuple[str, ...]:
        return tuple(title for _, title in path)

    def emit(text: str, page_numbers: set[int], section: tuple[str, ...]) -> None:
        chunks.append(
            Chunk(
                index=len(chunks),
                text=text,
                token_count=len(encoder.encode(text)),
                pages=tuple(sorted(page_numbers)),
                section=section,
            )
        )

    def has_text() -> bool:
        return any(b.kind != "heading" for b in pending)

    def flush() -> None:
        nonlocal pending, pending_path
        if pending:
            text = "\n\n".join(b.text for b in pending)
            emit(text, {b.page for b in pending}, pending_path or current_path())
        pending = []
        pending_path = None

    def fits(extra: str) -> bool:
        joined = "\n\n".join([b.text for b in pending] + [extra])
        return len(encoder.encode(joined)) <= cap

    for block in blocks:
        if block.kind == "heading":
            stats.headings += 1
            if has_text():
                flush()
            while path and path[-1][0] >= block.level:
                path.pop()
            path.append((block.level, block.title))
            pending.append(block)
        elif block.kind == "table":
            stats.tables += 1
            if has_text():
                flush()
            headings = "\n\n".join(b.text for b in pending)
            heading_pages = {b.page for b in pending}
            pending = []
            pending_path = None
            for text, carries_headings in _table_pieces(block, headings, encoder, cap, stats):
                numbers = {block.page} | (heading_pages if carries_headings else set())
                emit(text, numbers, current_path())
        else:
            if len(encoder.encode(block.text)) > cap:
                stats.paragraphs_split += 1
                texts = _split_text(block.text, encoder, cap)
            else:
                texts = [block.text]
            for text in texts:
                if pending and not fits(text):
                    flush()
                if pending_path is None:
                    pending_path = current_path()
                pending.append(_Block("text", text, block.page))
    flush()
    return chunks, stats


def chunk_structured(
    pages: Sequence[tuple[int, str]], encoder: Encoder, cap: int = CHUNK_TOKENS
) -> list[Chunk]:
    """``chunk_structured_with_stats`` without the statistics."""
    return chunk_structured_with_stats(pages, encoder, cap)[0]


# Anything that cuts pages into chunks can be handed to the ingest command in place of the
# fixed-size chunker: it takes (page number, text) pairs and a tokenizer.
Chunker = Callable[[Sequence[tuple[int, str]], Encoder], list[Chunk]]


# Kept only to reproduce row 4 (parent/child chunks, dropped). The app does not use it.
def chunk_children(
    pages: Sequence[tuple[int, str]],
    encoder: Encoder,
    size: int = CHILD_TOKENS,
    min_last: int = CHILD_MIN_LAST_TOKENS,
) -> list[Chunk]:
    """Cut every page into children: consecutive windows of ``size`` tokens.

    A child never crosses a page, so its page is exactly one page and the page is its parent.
    There is no overlap. A page shorter than ``size`` is one child. If the last window of a page
    is shorter than ``min_last`` tokens it is joined to the window before it (so a child can have
    up to ``size + min_last - 1`` tokens). Pages with no text give no children.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    chunks: list[Chunk] = []
    for page, text in pages:
        if not text.strip():
            continue
        ids = encoder.encode(text)
        windows = [ids[start : start + size] for start in range(0, len(ids), size)]
        if len(windows) > 1 and len(windows[-1]) < min_last:
            short_last = windows.pop()
            windows[-1] = windows[-1] + short_last
        for window in windows:
            piece = encoder.decode(window)
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=piece,
                    token_count=len(encoder.encode(piece)),
                    pages=(page,),
                )
            )
    return chunks


# --- CSV: whole rows, the header repeated ------------------------------------------------------


@dataclass(frozen=True)
class CsvLayout:
    """What the CSV reader knows about its one page of lines, one a row: whether the first line
    is the header, and the row number in the file of every line, in order."""

    header: bool
    rows: tuple[int, ...]


def rows_label(first: int, last: int) -> str:
    return f"row {first}" if first == last else f"rows {first}-{last}"


def chunk_csv(
    pages: Sequence[tuple[int, str]], encoder: Encoder, layout: CsvLayout, cap: int = CHUNK_TOKENS
) -> list[Chunk]:
    """Cut the lines of a CSV (one a row) into chunks of whole rows, at most ``cap`` tokens.

    The rules:
      * Rows are packed in order and never cut, except a single row that is over the limit on
        its own: it is cut by tokens, each piece labelled "part k of n" in its section.
      * The header line, if there is one, is repeated at the top of every chunk and counted in
        the limit. A header longer than half the limit is not repeated (it would leave no room):
        it is then the first row like any other.
      * Every chunk's section is its row range ("rows 2-41", or "row 7"), the rows as numbered
        in the file. The caller puts the file name in front. Its page is 1.
      * Blank rows add nothing.
    """
    if cap < 1:
        raise ValueError("cap must be at least 1")
    lines = [line for _, text in pages for line in text.split("\n")]
    numbers = (
        list(layout.rows) if len(layout.rows) == len(lines) else list(range(1, len(lines) + 1))
    )

    def tokens(text: str) -> int:
        return len(encoder.encode(text))

    header, header_number = "", 0
    if layout.header and lines and tokens(lines[0]) <= cap // 2:
        header, header_number = lines[0], numbers[0]
        lines, numbers = lines[1:], numbers[1:]
    header_tokens = tokens(header) + 1 if header else 0  # the header and its line break

    chunks: list[Chunk] = []

    def text_of(rows: Sequence[str]) -> str:
        return "\n".join([header, *rows] if header else rows)

    def emit(rows: list[tuple[int, str]], part: str = "") -> None:
        text = text_of([line for _, line in rows])
        count = tokens(text)
        if count > cap and len(rows) > 1:  # the line breaks joined into more tokens than counted
            half = len(rows) // 2
            emit(rows[:half])
            emit(rows[half:])
            return
        chunks.append(
            Chunk(
                index=len(chunks),
                text=text,
                token_count=count,
                pages=(1,),
                section=(rows_label(rows[0][0], rows[-1][0]) + part,),
            )
        )

    current: list[tuple[int, str]] = []
    used = header_tokens
    for number, line in zip(numbers, lines, strict=True):
        if not line.strip():
            continue
        size = tokens(line) + 1  # the row and its line break
        if current and used + size > cap:
            emit(current)
            current, used = [], header_tokens
        if header_tokens + size <= cap:
            current.append((number, line))
            used += size
            continue
        room = max(cap - header_tokens, 1)
        pieces = _split_tokens(line, encoder, room)
        for k, piece in enumerate(pieces, 1):
            emit([(number, piece)], f", part {k} of {len(pieces)}")
    if current:
        emit(current)
    if not chunks and header:  # only blank rows under the header: the header alone
        chunks.append(
            Chunk(0, header, tokens(header), (1,), (rows_label(header_number, header_number),))
        )
    return chunks
