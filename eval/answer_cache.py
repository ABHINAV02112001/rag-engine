"""A local cache of finished answers, so rerunning an unchanged setup costs nothing.

An answer is reused only if EVERYTHING that could change it is the same: the pipeline settings
(models, k, prompt), the question, and a fingerprint of the documents stored in the workspace.
Re-ingest a document and the fingerprint changes, so stale answers are never served.

The cache file holds the answer text and which chunks were retrieved (their database ids), but
no passage text: passages are read back from the database when an answer is reused. The file
lives in eval/results/, which git ignores.
"""

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.common.db import scope_to_workspace
from src.common.interfaces import Pipeline
from src.common.models import Chunk
from src.common.types import Answer, Citation, RetrievedChunk


class BudgetExceeded(Exception):
    """The next answer would be paid for after the spending cap has been reached."""


def corpus_fingerprint(
    session_factory: sessionmaker[Session], workspace_id: str, embedding_model: str
) -> str:
    """A short string that changes whenever the workspace's stored chunks change."""
    with session_factory() as session:
        scope_to_workspace(session, workspace_id)
        count, last_id, tokens = session.execute(
            select(
                func.count(),
                func.coalesce(func.max(Chunk.id), 0),
                func.coalesce(func.sum(Chunk.token_count), 0),
            ).where(Chunk.workspace_id == workspace_id, Chunk.embedding_model == embedding_model)
        ).one()
    return f"{count}:{last_id}:{tokens}"


def answer_cache_key(parts: dict[str, Any], fingerprint: str, question: str) -> str:
    """A hash of the pipeline settings, the stored documents and the question."""
    payload = json.dumps(
        {"parts": parts, "corpus": fingerprint, "question": question},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedAnswer:
    text: str
    abstained: bool
    chunks: list[dict[str, Any]]  # document, pages, rank, chunk_id (no text)
    cost_usd: float | None  # what the answer cost when it was first made
    latency_seconds: float  # how long it took when it was first made
    # Cited answers only (row 10 onward). Rows written before then have neither field.
    citations: list[dict[str, Any]] = field(default_factory=list)
    parse_failed: bool = False


class AnswerCache:
    """Answers saved in a JSON Lines file, one per line."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._answers: dict[str, CachedAnswer] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._answers[row["key"]] = CachedAnswer(
                        text=row["text"],
                        abstained=row["abstained"],
                        chunks=row["chunks"],
                        cost_usd=row["cost_usd"],
                        latency_seconds=row["latency_seconds"],
                        citations=row.get("citations", []),
                        parse_failed=row.get("parse_failed", False),
                    )
                except (ValueError, KeyError):
                    continue  # a half-written last line (for example after a crash) is ignored

    def get(self, key: str) -> CachedAnswer | None:
        return self._answers.get(key)

    def put(self, key: str, answer: CachedAnswer) -> None:
        self._answers[key] = answer
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "key": key,
            "text": answer.text,
            "abstained": answer.abstained,
            "chunks": answer.chunks,
            "cost_usd": answer.cost_usd,
            "latency_seconds": answer.latency_seconds,
        }
        if answer.citations or answer.parse_failed:  # rows without them keep their old form
            row["citations"] = answer.citations
            row["parse_failed"] = answer.parse_failed
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._answers)


class CachedPipeline:
    """Wraps a pipeline: reuses saved answers and stops before spending past a cap.

    A reused answer reports the cost and latency it had when it was first made, so results stay
    comparable between runs. ``spent_this_run`` is what this run actually paid.
    """

    def __init__(
        self,
        inner: Pipeline,
        cache: AnswerCache,
        *,
        key_parts: dict[str, Any],
        fingerprint: str,
        session_factory: sessionmaker[Session],
        workspace_id: str,
        max_spend_usd: float,
        read_only: bool = False,
    ) -> None:
        self.name = inner.name
        self._inner = inner
        self._cache = cache
        self._key_parts = key_parts
        self._fingerprint = fingerprint
        self._session_factory = session_factory
        self._workspace_id = workspace_id
        self._max_spend = max_spend_usd
        self._read_only = read_only
        self._cost_known = True
        self._reported = 0.0
        self.spent_this_run = 0.0
        self.cache_hits = 0
        self.cache_misses = 0
        self.last_latency_seconds: float | None = None

    def cost_so_far(self) -> float | None:
        """Cost of every answer given so far, counting reused ones at their original cost."""
        return self._reported if self._cost_known else None

    def answer(self, question: str) -> Answer:
        self.last_latency_seconds = None  # never leave the previous question's value behind
        key = answer_cache_key(self._key_parts, self._fingerprint, question)
        cached = self._cache.get(key)
        if cached is not None:
            reloaded = self._reload(cached)
            if reloaded is not None:
                self.cache_hits += 1
                self.last_latency_seconds = cached.latency_seconds
                if cached.cost_usd is None:
                    self._cost_known = False
                else:
                    self._reported += cached.cost_usd
                return reloaded

        if self.spent_this_run >= self._max_spend:
            raise BudgetExceeded
        self.cache_misses += 1
        before = self._inner_cost()
        started = time.perf_counter()
        try:
            answer = self._inner.answer(question)
        finally:
            # Money is spent even if the call then fails, so it counts toward the cap.
            spent = max(0.0, self._inner_cost() - before)
            self.spent_this_run += spent
            self._reported += spent
        elapsed = time.perf_counter() - started
        self.last_latency_seconds = elapsed
        if not self._read_only:
            self._cache.put(
                key,
                CachedAnswer(
                    text=answer.text,
                    abstained=answer.abstained,
                    chunks=[
                        {
                            "document": c.document,
                            "pages": list(c.pages),
                            "rank": c.rank,
                            "chunk_id": c.chunk_id,
                        }
                        for c in answer.chunks
                    ],
                    cost_usd=spent if self._cost_known else None,
                    latency_seconds=round(elapsed, 4),
                    citations=[c.model_dump() for c in answer.citations],
                    parse_failed=answer.parse_failed,
                ),
            )
        return answer

    def _inner_cost(self) -> float:
        cost = getattr(self._inner, "cost_so_far", lambda: None)()
        if cost is None:
            self._cost_known = False
            return 0.0
        return float(cost)

    def _reload(self, cached: CachedAnswer) -> Answer | None:
        """Rebuild the answer with its passages. None if a passage no longer exists (stale)."""
        ids = [c["chunk_id"] for c in cached.chunks]
        texts: dict[int, str] = {}
        if ids and all(i is not None for i in ids):
            texts = self._passage_texts(ids)
            if len(texts) != len(set(ids)):
                return None
        chunks = [
            RetrievedChunk(
                document=c["document"],
                pages=c["pages"],
                rank=c["rank"],
                chunk_id=c["chunk_id"],
                text=texts.get(c["chunk_id"]),
            )
            for c in cached.chunks
        ]
        return Answer(
            text=cached.text,
            abstained=cached.abstained,
            chunks=chunks,
            citations=[Citation(**c) for c in cached.citations],
            parse_failed=cached.parse_failed,
        )

    def _passage_texts(self, ids: Sequence[int]) -> dict[int, str]:
        with self._session_factory() as session:
            scope_to_workspace(session, self._workspace_id)
            rows = session.execute(
                select(Chunk.id, Chunk.text).where(
                    Chunk.id.in_(set(ids)), Chunk.workspace_id == self._workspace_id
                )
            ).all()
        return {row.id: row.text for row in rows}
