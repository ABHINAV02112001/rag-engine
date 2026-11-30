"""The parse cache: parsing is slow, so each file is parsed once per parser version.

A cache entry is one JSON file, named after the file's content hash (SHA-256 of its bytes) and
the parser's name. The parser's name carries its version and settings, for example
"docling 2.154.0 ocr=off tables=accurate", so changing the version or any setting reads and
writes a different entry. Changing the file changes the hash, so an edited file is parsed again.

An entry holds the parser's raw page texts (before cleaning, see parsers.read_document) and the
seconds the original parse took, so a later run can report parse time per page without
repeating the work.

Safety:
  * Entries are written to a temporary file and then renamed, so a run that is stopped in the
    middle never leaves a half-written entry. That also makes a long run resumable: finished
    documents are found in the cache, the rest are parsed.
  * An entry that cannot be read, or does not match its name, counts as missing and is parsed
    again. A broken cache never breaks a run.
  * The cache holds document text, so it lives under data/ (ignored by git). Nothing here prints
    or logs page text.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from src.common.interfaces import Parser
from src.common.types import PageText, ParsedDocument

CACHE_FORMAT = 2  # raise this if the file layout below ever changes (2: added left_out)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "parsed"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _name_hash(parser_name: str) -> str:
    return hashlib.sha256(parser_name.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheEntry:
    document: ParsedDocument
    seconds: float  # how long the original parse took (not the time to read the cache)


class ParseCache:
    def __init__(self, root: Path = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)

    def path_for(self, file_hash: str, parser_name: str) -> Path:
        return self.root / f"{file_hash}--{_name_hash(parser_name)}.json"

    def get(self, file_hash: str, parser_name: str) -> CacheEntry | None:
        """The saved parse, or None if there is none (or it cannot be trusted)."""
        path = self.path_for(file_hash, parser_name)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if (
                raw["format"] != CACHE_FORMAT
                or raw["file_sha256"] != file_hash
                or raw["parser"] != parser_name
            ):
                return None
            pages = [
                PageText(
                    page=int(p["page"]),
                    text=str(p["text"]),
                    error=p["error"],
                    left_out=str(p["left_out"]),
                )
                for p in raw["pages"]
            ]
            return CacheEntry(
                document=ParsedDocument(pages=pages, encrypted=bool(raw["encrypted"])),
                seconds=float(raw["seconds"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(
        self, file_hash: str, parser_name: str, document: ParsedDocument, seconds: float
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path_for(file_hash, parser_name)
        payload = {
            "format": CACHE_FORMAT,
            "file_sha256": file_hash,
            "parser": parser_name,
            "seconds": seconds,
            "encrypted": document.encrypted,
            "pages": [
                {"page": p.page, "text": p.text, "error": p.error, "left_out": p.left_out}
                for p in document.pages
            ],
        }
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)  # one step: readers see the old entry or the new one
        finally:
            temporary.unlink(missing_ok=True)


class CachedParser:
    """Wraps any parser: returns the saved parse when there is one, otherwise parses and saves.

    It follows the same ``Parser`` interface, with the same name, so it can be used anywhere a
    parser can. Parse errors are not cached: a file that failed is tried again next time.
    """

    def __init__(self, parser: Parser, cache: ParseCache | None = None) -> None:
        self.parser = parser
        self.cache = cache or ParseCache()

    @property
    def name(self) -> str:
        return self.parser.name

    def parse(self, path: Path) -> ParsedDocument:
        return self.parse_timed(path)[0]

    def parse_timed(self, path: Path) -> tuple[ParsedDocument, float, bool]:
        """The parse, the seconds the original parse took, and whether it came from the cache."""
        file_hash = file_sha256(path)
        entry = self.cache.get(file_hash, self.name)
        if entry is not None:
            return entry.document, entry.seconds, True
        started = time.perf_counter()
        document = self.parser.parse(path)
        seconds = time.perf_counter() - started
        self.cache.put(file_hash, self.name, document, seconds)
        return document, seconds, False
