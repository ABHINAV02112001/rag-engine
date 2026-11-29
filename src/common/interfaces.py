"""Small interfaces so each swappable piece can be replaced behind a stable contract."""

from pathlib import Path
from typing import Protocol

from src.common.types import Answer, ParsedDocument


class Pipeline(Protocol):
    """Anything that can answer a question. The eval harness only needs this."""

    name: str

    def answer(self, question: str) -> Answer: ...


class Parser(Protocol):
    """Turns one file into page texts. Every parser (pypdf now, Docling next) follows this.

    A parser returns the text exactly as it read it. Cleaning, counting what the cleaning removed
    and rejecting scanned PDFs happen afterwards, in one shared place (src/ingestion/parsers.py),
    so that every parser is treated the same way.
    """

    # Name and version, stored with every document, e.g. "pypdf 7.2.0".
    name: str

    def parse(self, path: Path) -> ParsedDocument: ...
