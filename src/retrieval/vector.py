"""Vector search over stored chunks.

Every search is limited to ONE workspace and ONE embedding model, and both are required
arguments, so a caller cannot forget the filter. Vectors from different embedding models are
never compared with each other. This is exact search (no approximate index), which is fast
enough for tens of thousands of chunks and gives the same answer every time. The app asks for the
10 closest chunks; the default of 5 is row 1's (eval/ablation.md).

Nothing here prints or logs chunk text or the query.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.common.db import scope_to_workspace
from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document
from src.common.types import RetrievedChunk


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    document: str  # the document's name, e.g. WALMART_2019_10K
    pages: tuple[int, ...]  # 1-based PDF pages of the chunk (always (1,) for formats without pages)
    text: str
    distance: float  # cosine distance: 0 is identical, 1 is unrelated, 2 is opposite
    rank: int  # 1 is the closest
    # The headings above the chunk, outermost first. Empty for PDFs and for files without
    # headings. Formats without pages are cited by this instead of by page.
    section: tuple[str, ...] = ()
    source_format: str = "pdf"  # pdf, markdown, text, html, docx or csv


def search(
    session: Session,
    *,
    workspace_id: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    k: int = 5,
) -> list[SearchHit]:
    """The ``k`` chunks closest to the query, from this workspace, made by this model."""
    if not workspace_id:
        raise ValueError("workspace_id is required")
    if not embedding_model:
        raise ValueError("embedding_model is required")
    if k < 1:
        raise ValueError("k must be at least 1")
    if len(query_embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"the query vector must have {EMBEDDING_DIMENSIONS} numbers")
    if not all(math.isfinite(x) for x in query_embedding):
        raise ValueError("the query vector contains a value that is not a finite number")

    scope_to_workspace(session, workspace_id)
    distance = Chunk.embedding.cosine_distance(list(query_embedding)).label("distance")
    rows = session.execute(
        select(
            Chunk.id,
            Document.name,
            Chunk.pages,
            Chunk.text,
            Chunk.section,
            Document.source_format,
            distance,
        )
        .join(
            Document,
            (Document.id == Chunk.document_id) & (Document.workspace_id == Chunk.workspace_id),
        )
        .where(
            Chunk.workspace_id == workspace_id,
            Document.workspace_id == workspace_id,
            Chunk.embedding_model == embedding_model,
        )
        .order_by(distance, Chunk.id)  # the id breaks ties, so results never shuffle
        .limit(k)
    ).all()
    return [
        SearchHit(
            chunk_id=row.id,
            document=row.name,
            pages=tuple(row.pages),
            text=row.text,
            distance=float(row.distance),
            rank=rank,
            section=tuple(row.section or ()),
            source_format=row.source_format,
        )
        for rank, row in enumerate(rows, start=1)
    ]


def as_retrieved(hits: Sequence[SearchHit]) -> list[RetrievedChunk]:
    """The form the evaluation harness scores. The text rides along in memory, never in dumps."""
    return [
        RetrievedChunk(
            document=h.document,
            pages=list(h.pages),
            rank=h.rank,
            chunk_id=h.chunk_id,
            text=h.text,
            section=list(h.section),
        )
        for h in hits
    ]
