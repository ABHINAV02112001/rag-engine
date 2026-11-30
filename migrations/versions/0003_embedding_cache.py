"""Add the embedding cache: one paid-for vector per (workspace, model, text hash).

Only a new table is created. The documents and chunks tables, and every vector in them, are not
touched. Nothing points at the new table, and it points at nothing, so cached vectors outlive the
documents they were made for. Downgrade drops exactly this table; what is lost is cached vectors
(money, not data: they can be bought again).

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small


def upgrade() -> None:
    op.create_table(
        "embedding_cache",
        sa.Column("workspace_id", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("text_sha256", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint(
            "workspace_id", "embedding_model", "text_sha256", name="pk_embedding_cache"
        ),
        sa.CheckConstraint("workspace_id <> ''", name="ck_embedding_cache_workspace_not_empty"),
        sa.CheckConstraint("embedding_model <> ''", name="ck_embedding_cache_model_not_empty"),
        sa.CheckConstraint("text_sha256 ~ '^[0-9a-f]{64}$'", name="ck_embedding_cache_sha256"),
        sa.CheckConstraint("token_count >= 0", name="ck_embedding_cache_tokens"),
    )


def downgrade() -> None:
    op.drop_table("embedding_cache")
