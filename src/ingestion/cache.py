"""The parse cache: parsing is slow, so each file is parsed once per parser version.

A cache entry is one JSON file, named after the file's content hash (SHA-256 of its bytes) and
the parser's name. The parser's name carries its version and settings, for example
"docling 2.154.0 ocr=off tables=accurate", so changing the version or any setting reads and
writes a different entry. Changing the file changes the hash, so an edited file is parsed again.

An entry holds everything the parser returned: the raw page texts (before cleaning, see
parsers.read_document) and the scan's counts of hidden text. It also holds the seconds the original
parse took, so a later run can report parse time per page without repeating the work.

Safety:
  * Entries are written to a temporary file and then renamed, so a run that is stopped in the
    middle never leaves a half-written entry. That also makes a long run resumable: finished
    documents are found in the cache, the rest are parsed.
  * An entry that cannot be read, or does not match its name, counts as missing and is parsed
    again. A broken cache never breaks a run.
  * The cache holds document text, so it lives under data/ (ignored by git). Nothing here prints
    or logs page text.

The parse cache is kept only to reproduce rows 2 to 4 (the parser and chunking comparisons). The
app does not use it. The app does use the embedding cache, in the second half of this file, which
keeps paid-for vectors in Postgres.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from src.common.db import scope_to_workspace
from src.common.interfaces import Parser
from src.common.models import EmbeddingCacheEntry
from src.common.types import PageText, ParsedDocument
from src.ingestion.embedder import Embedder, EmbeddingResult, embed_texts, make_batches

# Raise this if the file layout below ever changes (2: added left_out; 3: added the scan's counts).
CACHE_FORMAT = 3
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "parsed"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _name_hash(parser_name: str) -> str:
    return hashlib.sha256(parser_name.encode("utf-8")).hexdigest()[:16]


def _readable_format(entry_format: object, parser_name: str) -> bool:
    """Whether an entry of this layout holds everything this parser reports.

    A layout 2 entry has no hidden-text counts. Our own readers ("... reader 2") count hidden
    text, so theirs are parsed again. The other parsers never count any, so nothing is missing from
    theirs, and Docling's, which take hours to make, stay usable.
    """
    if entry_format == 2:
        return " reader " not in parser_name
    return entry_format == CACHE_FORMAT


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
                not _readable_format(raw["format"], parser_name)
                or raw["file_sha256"] != file_hash
                or raw["parser"] != parser_name
            ):
                return None
            counted = raw["format"] == CACHE_FORMAT  # layout 2 has no counts: see above
            pages = [
                PageText(
                    page=int(p["page"]),
                    text=str(p["text"]),
                    error=p["error"],
                    left_out=str(p["left_out"]),
                    hidden_characters=int(p["hidden_characters"]) if counted else 0,
                )
                for p in raw["pages"]
            ]
            return CacheEntry(
                document=ParsedDocument(
                    pages=pages,
                    encrypted=bool(raw["encrypted"]),
                    hidden=dict(raw["hidden"]) if counted else {},
                    unscanned=int(raw["unscanned"]) if counted else 0,
                    kept=dict(raw["kept"]) if counted else {},
                ),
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
            "hidden": document.hidden,
            "unscanned": document.unscanned,
            "kept": document.kept,
            "pages": [
                {
                    "page": p.page,
                    "text": p.text,
                    "error": p.error,
                    "left_out": p.left_out,
                    "hidden_characters": p.hidden_characters,
                }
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


# --- the embedding cache ---------------------------------------------------------------------
#
# Vectors that were paid for are kept in Postgres (table embedding_cache, migration 0003), keyed
# by workspace, embedding model and the SHA-256 of the exact text that was sent. A different
# model, another workspace or a changed character is a different key, so a vector is never
# reused where it does not belong. The table holds hashes and vectors, never document text.
#
# Every vector is written right after the request that paid for it, before the document is
# stored. If the run stops later (an error, the cost cap, a failed store) the money is not lost:
# the next run finds those vectors and sends only the rest.

LOOKUP_BATCH = 1000  # hashes per lookup query
STORE_BATCH = 500  # rows per insert statement


def text_sha256(text: str) -> str:
    """Hash of the exact text, as UTF-8. Not normalised: it must be what is sent to the model."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachePlan:
    """What a list of texts needs: which vectors are already known and which must be bought."""

    hashes: list[str]  # one per text, same order
    found: dict[str, tuple[list[float], int]]  # hash -> (vector, token count)
    to_send: list[int]  # first position of each distinct text that is not cached, in order
    reused_chunks: int  # texts that need no request: cached, or repeating another text
    saved_tokens: int  # their token counts added up


class EmbeddingCache:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def lookup(
        self, workspace: str, model: str, hashes: Sequence[str]
    ) -> dict[str, tuple[list[float], int]]:
        """The cached (vector, token count) for each known hash of this workspace and model."""
        wanted = list(dict.fromkeys(hashes))
        found: dict[str, tuple[list[float], int]] = {}
        with self.session_factory() as session:
            scope_to_workspace(session, workspace)
            for start in range(0, len(wanted), LOOKUP_BATCH):
                rows = session.execute(
                    select(
                        EmbeddingCacheEntry.text_sha256,
                        EmbeddingCacheEntry.embedding,
                        EmbeddingCacheEntry.token_count,
                    ).where(
                        EmbeddingCacheEntry.workspace_id == workspace,
                        EmbeddingCacheEntry.embedding_model == model,
                        EmbeddingCacheEntry.text_sha256.in_(wanted[start : start + LOOKUP_BATCH]),
                    )
                )
                for text_hash, vector, tokens in rows:
                    found[text_hash] = ([float(x) for x in vector], int(tokens))
        return found

    def store(
        self, workspace: str, model: str, items: Sequence[tuple[str, Sequence[float], int]]
    ) -> None:
        """Save (hash, vector, token count) items. A key that already exists is left as it is."""
        with self.session_factory() as session, session.begin():
            scope_to_workspace(session, workspace)
            for start in range(0, len(items), STORE_BATCH):
                rows = [
                    {
                        "workspace_id": workspace,
                        "embedding_model": model,
                        "text_sha256": text_hash,
                        "embedding": list(vector),
                        "token_count": tokens,
                    }
                    for text_hash, vector, tokens in items[start : start + STORE_BATCH]
                ]
                session.execute(
                    pg_insert(EmbeddingCacheEntry).values(rows).on_conflict_do_nothing()
                )

    def plan(
        self, workspace: str, model: str, texts: Sequence[str], token_counts: Sequence[int]
    ) -> CachePlan:
        """Look the texts up (read-only) and work out what would have to be sent."""
        if len(texts) != len(token_counts):
            raise ValueError("texts and token_counts must have the same length")
        hashes = [text_sha256(t) for t in texts]
        found = self.lookup(workspace, model, hashes)
        to_send: list[int] = []
        seen: set[str] = set()
        for position, text_hash in enumerate(hashes):
            if text_hash not in found and text_hash not in seen:
                seen.add(text_hash)
                to_send.append(position)
        sent_tokens = sum(token_counts[p] for p in to_send)
        return CachePlan(
            hashes=hashes,
            found=found,
            to_send=to_send,
            reused_chunks=len(texts) - len(to_send),
            saved_tokens=sum(token_counts) - sent_tokens,
        )


@dataclass(frozen=True)
class CachedEmbedding:
    vectors: list[list[float]]  # one per input text, in the same order
    billed_tokens: int  # tokens OpenAI charged for (the misses only)
    reused_chunks: int  # texts that needed no request (cached, or a repeat within the call)
    saved_tokens: int  # the token counts of those texts
    cache_write_failures: int = 0  # requests whose vectors could not be saved to the cache


def _offset_guard(
    before_request: Callable[[int], None] | None, already_sent: int
) -> Callable[[int], None] | None:
    """Make a guard that sees the running total of the whole call, not just one request."""
    if before_request is None:
        return None
    return lambda tokens: before_request(already_sent + tokens)


def embed_with_cache(
    embedder: Embedder,
    cache: EmbeddingCache,
    workspace: str,
    model: str,
    texts: Sequence[str],
    token_counts: Sequence[int],
    *,
    before_request: Callable[[int], None] | None = None,
    embed: Callable[..., EmbeddingResult] = embed_texts,
) -> CachedEmbedding:
    """Embed the texts, sending only the ones that are not cached. Order is preserved.

    ``before_request(tokens_so_far)`` works as in ``embed_texts`` but counts only the tokens of
    texts that are really sent, so a run where everything is cached never calls it.

    If a request fails (or ``before_request`` stops the run) part-way, the exception carries a
    ``billed_tokens`` attribute, and the vectors of the requests that did succeed are already
    in the cache. A cache that cannot be read fails the call before any money is spent; one
    that cannot be written only loses the saving (``cache_write_failures``).
    """
    if embedder.model != model:
        raise ValueError("the embedder makes vectors for a different model than the cache key")
    if len(texts) != len(token_counts):
        raise ValueError("texts and token_counts must have the same length")
    if any(not t.strip() for t in texts):
        raise ValueError("empty text cannot be embedded")

    plan = cache.plan(workspace, model, texts, token_counts)
    miss_texts = [texts[p] for p in plan.to_send]
    miss_counts = [token_counts[p] for p in plan.to_send]
    miss_hashes = [plan.hashes[p] for p in plan.to_send]
    bought: dict[str, list[float]] = {}  # hash -> vector bought in this call

    billed = 0
    sent = 0
    write_failures = 0
    try:
        for positions in make_batches(miss_counts):
            result = embed(
                embedder,
                [miss_texts[p] for p in positions],
                [miss_counts[p] for p in positions],
                before_request=_offset_guard(before_request, sent),
            )
            billed += result.billed_tokens  # paid for, whatever happens next
            sent += sum(miss_counts[p] for p in positions)
            items = [
                (miss_hashes[p], vector, miss_counts[p])
                for p, vector in zip(positions, result.vectors, strict=True)
            ]
            for text_hash, vector, _ in items:
                bought[text_hash] = vector
            try:
                cache.store(workspace, model, items)
            except Exception:  # the vectors are in hand; only the saving for next time is lost
                write_failures += 1
    except Exception as exc:
        exc.billed_tokens = billed + getattr(exc, "billed_tokens", 0)  # type: ignore[attr-defined]
        raise

    return CachedEmbedding(
        vectors=[bought[h] if h in bought else plan.found[h][0] for h in plan.hashes],
        billed_tokens=billed,
        reused_chunks=plan.reused_chunks,
        saved_tokens=plan.saved_tokens,
        cache_write_failures=write_failures,
    )
