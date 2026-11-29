"""Create the documents and chunks tables.

Revision ID: 0001
Revises: (none)
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("workspace_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("file_sha256", sa.Text(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("parser", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("workspace_id", "name", name="uq_documents_workspace_name"),
        sa.UniqueConstraint("id", "workspace_id", name="uq_documents_id_workspace"),
        sa.CheckConstraint("workspace_id <> ''", name="ck_documents_workspace_not_empty"),
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("workspace_id", sa.Text(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("pages", sa.ARRAY(sa.Integer()), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "workspace_id"],
            ["documents.id", "documents.workspace_id"],
            ondelete="CASCADE",
            name="fk_chunks_document_workspace",
        ),
        sa.UniqueConstraint(
            "document_id", "chunk_index", "embedding_model", name="uq_chunks_document_index_model"
        ),
        sa.CheckConstraint("workspace_id <> ''", name="ck_chunks_workspace_not_empty"),
        sa.CheckConstraint("embedding_model <> ''", name="ck_chunks_model_not_empty"),
        sa.CheckConstraint("cardinality(pages) > 0", name="ck_chunks_pages_not_empty"),
    )
    op.create_index("ix_chunks_workspace_model", "chunks", ["workspace_id", "embedding_model"])


def downgrade() -> None:
    op.drop_index("ix_chunks_workspace_model", table_name="chunks")
    op.drop_table("chunks")
    op.drop_table("documents")
    # The vector extension is left in place: other tables may use it.
