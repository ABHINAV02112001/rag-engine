"""Shared data types: what every parser returns, and what every pipeline returns."""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class PageText:
    """The text of one page, as a parser returned it."""

    page: int  # 1-based position in the file
    text: str
    error: str | None = None  # type of the error if this page could not be read
    # Text the parser read but deliberately left out of ``text``: Docling's page headers and
    # footers. Kept so "text a parser lost" is told apart from "text it dropped on purpose".
    left_out: str = ""
    # Characters of hidden text the reader removed from this page (the ingestion scan). They are
    # not in ``text``; cleaning adds them to the document's ``characters_removed``.
    hidden_characters: int = 0


@dataclass(frozen=True)
class ParsedDocument:
    """Everything a parser read from one file, before any cleaning."""

    pages: list[PageText]
    encrypted: bool = False  # True if the file was encrypted (opened with the empty password)
    # Pieces of hidden text removed, by reason: PDF text operators, HTML elements, DOCX runs or
    # Markdown comments. Counts only.
    hidden: dict[str, int] = field(default_factory=dict)
    unscanned: int = 0  # PDF pages or forms whose content could not be scanned (kept as read)
    # Hidden-looking text the scan kept because a reader can see it (white text on a drawn or
    # shaded background), by reason. Counts only.
    kept: dict[str, int] = field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """One piece of a document that the pipeline retrieved for a question."""

    document: str
    # 1-based positions of the PDF pages this chunk covers.
    pages: list[int] = Field(min_length=1)
    # 1 is the best-ranked chunk.
    rank: int = Field(ge=1)
    # The chunk's id in the database, so a saved answer can be reloaded with its passages.
    chunk_id: int | None = None
    # The passage text, kept in memory for the faithfulness check. It is left out of every dump
    # (score files, caches) so that no document text is ever saved along with results.
    text: str | None = Field(default=None, exclude=True, repr=False)
    # The headings above the chunk, for formats cited by section instead of page. Headings are
    # document text too, so like ``text`` this stays in memory and is left out of every dump.
    section: list[str] = Field(default_factory=list, exclude=True, repr=False)


class Citation(BaseModel):
    """One claim of a cited answer (row 10 onward) and the passage it cites."""

    claim: str
    source: int  # the source number the model gave: 1 to k for the k passages shown
    page: int  # the page the model gave
    chunk_id: int | None = None  # the cited passage's chunk id; None if the source is not shown
    valid: bool = False  # the source number is one of the passages shown
    page_matches: bool = False  # the page is one of the cited passage's pages (reported only)
    numbers: int = 0  # numbers in the claim (reported only)
    numbers_found: int = 0  # of those, how many appear in the cited passage's text


class Answer(BaseModel):
    """What a pipeline returns for one question."""

    text: str
    # True when the system declined to answer because the evidence was weak.
    abstained: bool = False
    # Retrieved chunks, best first.
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    # Cited answers only (row 10 onward): the claims and what they cite, and whether the reply
    # could not be read (a parse failure counts as wrong and is never left out).
    citations: list[Citation] = Field(default_factory=list)
    parse_failed: bool = False
