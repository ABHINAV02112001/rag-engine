"""Small interfaces so each swappable piece can be replaced behind a stable contract."""

from pathlib import Path
from typing import Protocol

from src.common.types import Answer, ParsedDocument


class Pipeline(Protocol):
    """Anything that can answer a question. The eval harness only needs this."""

    name: str

    def answer(self, question: str) -> Answer: ...


class Parser(Protocol):
    """Turns one file into page texts. Every parser (pypdf, and the readers for the other file
    types in src/ingestion/formats.py) follows this.

    A parser returns the text exactly as it read it. Cleaning, counting what the cleaning removed
    and rejecting scanned PDFs happen afterwards, in one shared place (src/ingestion/parsers.py),
    so that every parser is treated the same way.
    """

    # Name and version, stored with every document, e.g. "pypdf 7.2.0".
    name: str
    # A parser may also set ``paginated = False`` (default True) when its format has no pages:
    # it then returns one page, and the scanned-PDF check is skipped (src/ingestion/formats.py).

    def parse(self, path: Path) -> ParsedDocument: ...
