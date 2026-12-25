"""Hybrid search: a vector list and a keyword list, merged by reciprocal rank fusion.

The settings are the ones fixed in eval/notes/retrieval.md for row 5, and are not tuned:

* vector list: the 30 closest chunks (the exact search of ``vector.search``);
* keyword list: the 30 best matches of Postgres full-text search, ranked by ``ts_rank_cd``,
  with the ``english`` configuration, on the chunk text as stored (the expression index of
  migration 0005);
* keyword query: the question's words joined with OR (the default joins them with AND, which
  matches almost nothing on a long question). It is built inside Postgres from the question,
  which travels as a bound parameter: the question never becomes part of the SQL text;
* both lists are limited to ONE workspace and ONE embedding model;
* merge: reciprocal rank fusion, score = sum over the lists of 1 / (60 + rank), then the top 5,
  ties broken by chunk id so results never shuffle.

``vector.search`` is used as it is: the vector-only path is not touched.

Nothing here prints or logs chunk text or the question.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from sqlalchemy import Select, Text, cast, func, literal_column, select
from sqlalchemy.dialects.postgresql import TSQUERY, TSVECTOR
from sqlalchemy.orm import Session

from src.common.db import scope_to_workspace
from src.common.models import EMBEDDING_DIMENSIONS, TEXT_SEARCH_CONFIG, Chunk, Document
from src.retrieval.vector import SearchHit, search

VECTOR_LIST_SIZE = 30
KEYWORD_LIST_SIZE = 30
RRF_CONSTANT = 60
TOP_K = 5

# The configuration name is a constant of ours, never user input, so it is written into the SQL.
# The expression must match the one the index was built on (migration 0005), or it is not used.
_CONFIG = literal_column(f"'{TEXT_SEARCH_CONFIG}'")
TEXT_VECTOR = func.to_tsvector(_CONFIG, Chunk.text, type_=TSVECTOR)


def reciprocal_rank_fusion(
    ranked_ids: Sequence[Sequence[int]], constant: int = RRF_CONSTANT
) -> list[tuple[int, float]]:
    """Merge ranked lists of chunk ids. Returns (id, score), best first.

    Each list gives a chunk 1 / (constant + rank), rank counted from 1. A chunk's score is the
    sum over the lists it is in. Equal scores are ordered by the smaller id.
    """
    scores: dict[int, float] = {}
    for ids in ranked_ids:
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def keyword_tsquery(question: str) -> Any:
    """The question's words joined with OR, as a Postgres text-search query.

    Postgres parses the question (stop words dropped, words reduced to their stems) with
    ``plainto_tsquery``, which joins them with AND ('a' & 'b'). Writing that out as text and
    swapping the ``&`` for ``|`` gives OR. The question is a bound parameter.
    """
    parsed = func.plainto_tsquery(_CONFIG, question)
    return cast(func.replace(cast(parsed, Text), " & ", " | "), TSQUERY)


def _validate(
    workspace_id: str, embedding_model: str, question: str, query_embedding: Sequence[float]
) -> None:
    if not workspace_id:
        raise ValueError("workspace_id is required")
    if not embedding_model:
        raise ValueError("embedding_model is required")
    if not question.strip():
        raise ValueError("the question is empty")
    if len(query_embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"the query vector must have {EMBEDDING_DIMENSIONS} numbers")
    if not all(math.isfinite(x) for x in query_embedding):
        raise ValueError("the query vector contains a value that is not a finite number")


def keyword_statement(
    *,
    workspace_id: str,
    question: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    limit: int,
) -> Select[Any]:
    """The keyword query: chunks of this workspace and model matching any word of the question.

    Best match first by ``ts_rank_cd`` (default normalisation), equal ranks by chunk id. The
    cosine distance to the question's vector is selected too, so a hit looks like a vector hit.
    """
    tsquery = keyword_tsquery(question)
    distance = Chunk.embedding.cosine_distance(list(query_embedding)).label("distance")
    return (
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
            TEXT_VECTOR.bool_op("@@")(tsquery),
        )
        .order_by(func.ts_rank_cd(TEXT_VECTOR, tsquery).desc(), Chunk.id)
        .limit(limit)
    )


def keyword_search(
    session: Session,
    *,
    workspace_id: str,
    question: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    k: int = KEYWORD_LIST_SIZE,
) -> list[SearchHit]:
    """The keyword list: up to ``k`` chunks matching any word of the question, best first."""
    _validate(workspace_id, embedding_model, question, query_embedding)
    if k < 1:
        raise ValueError("k must be at least 1")
    scope_to_workspace(session, workspace_id)
    rows = session.execute(
        keyword_statement(
            workspace_id=workspace_id,
            question=question,
            query_embedding=query_embedding,
            embedding_model=embedding_model,
            limit=k,
        )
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


def hybrid_search(
    session: Session,
    *,
    workspace_id: str,
    question: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    k: int = TOP_K,
    vector_list_size: int = VECTOR_LIST_SIZE,
    keyword_list_size: int = KEYWORD_LIST_SIZE,
    rrf_constant: int = RRF_CONSTANT,
) -> list[SearchHit]:
    """The ``k`` best chunks by reciprocal rank fusion of the vector and keyword lists.

    The size and constant arguments exist so tests can use small corpora; the defaults are the
    settings fixed for row 5. A hit keeps the cosine distance to the question's vector, whichever
    list found it, and is re-ranked 1..k by the fused score.
    """
    _validate(workspace_id, embedding_model, question, query_embedding)
    if k < 1 or vector_list_size < 1 or keyword_list_size < 1:
        raise ValueError("k and the list sizes must be at least 1")
    vector_hits = search(
        session,
        workspace_id=workspace_id,
        query_embedding=query_embedding,
        embedding_model=embedding_model,
        k=vector_list_size,
    )
    keyword_hits = keyword_search(
        session,
        workspace_id=workspace_id,
        question=question,
        query_embedding=query_embedding,
        embedding_model=embedding_model,
        k=keyword_list_size,
    )
    fused = reciprocal_rank_fusion(
        [[h.chunk_id for h in vector_hits], [h.chunk_id for h in keyword_hits]], rrf_constant
    )
    by_id = {h.chunk_id: h for h in keyword_hits}
    by_id.update({h.chunk_id: h for h in vector_hits})
    return [replace(by_id[chunk_id], rank=rank) for rank, (chunk_id, _) in enumerate(fused[:k], 1)]
