"""The database tables: documents and their chunks.

Rules the tables enforce, not just the code:
  * Every row carries a workspace_id (never empty). Queries must filter on it.
  * A chunk's workspace must be its document's workspace (a composite foreign key).
  * Every vector is stored with the name of the embedding model that made it.
  * Deleting a document deletes its chunks.
  * The embedding cache is keyed by workspace, model name and text hash, so a vector is never
    reused for a different model or another workspace. It holds no document text.
  * The web app's sessions, upload jobs and spend ledger hold no document text either. A
    session's workspace id is "web-" and 32 hex characters.

Change the tables only through a new Alembic migration in migrations/versions/.
"""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# text-embedding-3-small produces 1,536 numbers per text.
EMBEDDING_DIMENSIONS = 1536


# Kept only to reproduce row 5 (hybrid search, dropped). The app does not use keyword search.
# Keyword search runs on the chunk text through this Postgres text-search configuration. The
# index below (migration 0005) is built on the expression, so a query must use the same one.
TEXT_SEARCH_CONFIG = "english"
TEXT_SEARCH_INDEX = "ix_chunks_text_fts"
TEXT_SEARCH_EXPRESSION = f"to_tsvector('{TEXT_SEARCH_CONFIG}', text)"


# Removed characters are a part of the parsed ones; pages without text are a part of all pages.
TEXT_COUNTS_RULE = (
    "(characters_removed IS NULL OR "
    "(characters_removed >= 0 AND characters_removed <= characters_parsed)) AND "
    "(pages_without_text IS NULL OR "
    "(pages_without_text >= 0 AND pages_without_text <= page_count))"
)


# The file formats a document can come from. Only PDFs have real pages; a CSV is cited by rows.
SOURCE_FORMATS = ("pdf", "markdown", "text", "html", "docx", "csv")
SOURCE_FORMAT_RULE = "source_format IN (" + ", ".join(f"'{f}'" for f in SOURCE_FORMATS) + ")"


class Base(DeclarativeBase):
    pass


class Document(Base):
    """One uploaded file, parsed once."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)  # the id the questions use, e.g. WALMART_2019_10K
    file_sha256: Mapped[str] = mapped_column(Text)  # hash of the file's bytes
    page_count: Mapped[int] = mapped_column(Integer)
    parser: Mapped[str] = mapped_column(Text)  # e.g. "pypdf 7.2.0"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Text counts from src/ingestion/parsers.py. NULL for documents stored before they existed.
    characters_parsed: Mapped[int | None] = mapped_column(Integer)  # before cleaning
    characters_removed: Mapped[int | None] = mapped_column(Integer)  # by our cleaning
    pages_without_text: Mapped[int | None] = mapped_column(Integer)
    # The kind of file: PDFs are cited by page, the other formats by section.
    source_format: Mapped[str] = mapped_column(Text, server_default="pdf")

    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_documents_workspace_name"),
        # Lets chunks point at (id, workspace_id) together, so the two can never disagree.
        UniqueConstraint("id", "workspace_id", name="uq_documents_id_workspace"),
        CheckConstraint("workspace_id <> ''", name="ck_documents_workspace_not_empty"),
        CheckConstraint(TEXT_COUNTS_RULE, name="ck_documents_text_counts"),
        CheckConstraint(SOURCE_FORMAT_RULE, name="ck_documents_source_format"),
    )


class Chunk(Base):
    """One piece of a document, with the vector used to search for it."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[str] = mapped_column(Text)
    document_id: Mapped[int] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)  # 0-based position within the document
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    pages: Mapped[list[int]] = mapped_column(ARRAY(Integer))  # 1-based PDF pages, ascending
    # The headings this chunk sits under, outermost first. NULL for PDF chunks and for chunks
    # stored before this column existed; the other formats are cited by it.
    section: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    embedding_model: Mapped[str] = mapped_column(Text)  # the model that made ``embedding``
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "workspace_id"],
            ["documents.id", "documents.workspace_id"],
            ondelete="CASCADE",
            name="fk_chunks_document_workspace",
        ),
        UniqueConstraint(
            "document_id", "chunk_index", "embedding_model", name="uq_chunks_document_index_model"
        ),
        CheckConstraint("workspace_id <> ''", name="ck_chunks_workspace_not_empty"),
        CheckConstraint("embedding_model <> ''", name="ck_chunks_model_not_empty"),
        CheckConstraint("cardinality(pages) > 0", name="ck_chunks_pages_not_empty"),
        # Searches always filter on these two first.
        Index("ix_chunks_workspace_model", "workspace_id", "embedding_model"),
        # Full-text index for keyword search: an expression index, so no column is added.
        Index(TEXT_SEARCH_INDEX, sql_text(TEXT_SEARCH_EXPRESSION), postgresql_using="gin"),
    )


class EmbeddingCacheEntry(Base):
    """A vector that was paid for once, found again by the hash of the exact text embedded."""

    __tablename__ = "embedding_cache"

    workspace_id: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str] = mapped_column(Text)
    text_sha256: Mapped[str] = mapped_column(Text)  # SHA-256 (hex) of the text sent, as UTF-8
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    token_count: Mapped[int] = mapped_column(Integer)  # to report how many tokens a hit saved
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        PrimaryKeyConstraint(
            "workspace_id", "embedding_model", "text_sha256", name="pk_embedding_cache"
        ),
        CheckConstraint("workspace_id <> ''", name="ck_embedding_cache_workspace_not_empty"),
        CheckConstraint("embedding_model <> ''", name="ck_embedding_cache_model_not_empty"),
        CheckConstraint("text_sha256 ~ '^[0-9a-f]{64}$'", name="ck_embedding_cache_sha256"),
        CheckConstraint("token_count >= 0", name="ck_embedding_cache_tokens"),
    )


# --- the web app (migration 0007) ---------------------------------------------------------------

# A session's own workspace. The sample document's workspace ("web-sample") is not one of them.
SESSION_WORKSPACE_PATTERN = "^web-[0-9a-f]{32}$"
JOB_STATUSES = ("queued", "running", "done", "failed")
SPEND_KINDS = ("embedding", "answer", "total_reset")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class WebSession(Base):
    """One anonymous session of the web app and what it has used of its quotas."""

    __tablename__ = "web_sessions"

    workspace_id: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # A salted hash of the network address that opened the session, cleared after an hour.
    address_hash: Mapped[str | None] = mapped_column(Text)
    files_used: Mapped[int] = mapped_column(Integer, server_default="0")
    pdf_pages_used: Mapped[int] = mapped_column(Integer, server_default="0")
    tokens_used: Mapped[int] = mapped_column(Integer, server_default="0")
    questions_used: Mapped[int] = mapped_column(Integer, server_default="0")
    last_question_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", name="pk_web_sessions"),
        CheckConstraint(
            f"workspace_id ~ '{SESSION_WORKSPACE_PATTERN}'", name="ck_web_sessions_workspace"
        ),
        CheckConstraint("expires_at > created_at", name="ck_web_sessions_expiry"),
        CheckConstraint(
            "files_used >= 0 AND pdf_pages_used >= 0 AND tokens_used >= 0 AND questions_used >= 0",
            name="ck_web_sessions_counts",
        ),
        Index("ix_web_sessions_expires_at", "expires_at"),
    )


class IngestJob(Base):
    """One upload: its status, its progress in pages and, if it failed, a plain reason."""

    __tablename__ = "ingest_jobs"

    id: Mapped[int] = mapped_column(Integer)
    workspace_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("web_sessions.workspace_id", ondelete="CASCADE", name="fk_ingest_jobs_session"),
    )
    file_name: Mapped[str] = mapped_column(Text)  # display text only, never used as a path
    status: Mapped[str] = mapped_column(Text, server_default="queued")
    pages_total: Mapped[int | None] = mapped_column(Integer)
    pages_done: Mapped[int] = mapped_column(Integer, server_default="0")
    error: Mapped[str | None] = mapped_column(Text)  # a plain reason, never the file's text
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        PrimaryKeyConstraint("id", name="pk_ingest_jobs"),
        CheckConstraint(_in("status", JOB_STATUSES), name="ck_ingest_jobs_status"),
        CheckConstraint(
            "pages_done >= 0 AND (pages_total IS NULL OR pages_done <= pages_total)",
            name="ck_ingest_jobs_pages",
        ),
        Index("ix_ingest_jobs_workspace", "workspace_id"),
    )


class WebSpend(Base):
    """The spend ledger. A row is a reservation (no spent_usd) until it is settled. It has no
    foreign key, so the spend outlives the session it was made for."""

    __tablename__ = "web_spend"

    id: Mapped[int] = mapped_column(BigInteger)
    workspace_id: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    reserved_usd: Mapped[float] = mapped_column(Numeric(12, 6))
    spent_usd: Mapped[float | None] = mapped_column(Numeric(12, 6))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        PrimaryKeyConstraint("id", name="pk_web_spend"),
        CheckConstraint(_in("kind", SPEND_KINDS), name="ck_web_spend_kind"),
        CheckConstraint(
            "reserved_usd >= 0 AND (spent_usd IS NULL OR spent_usd >= 0)",
            name="ck_web_spend_amounts",
        ),
        CheckConstraint("(spent_usd IS NULL) = (settled_at IS NULL)", name="ck_web_spend_settled"),
        Index("ix_web_spend_created_at", "created_at"),
    )
