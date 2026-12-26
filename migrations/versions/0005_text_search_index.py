"""Add a full-text index on the chunk text, for keyword search.

Kept only to reproduce row 5 (hybrid search, dropped: eval/notes/retrieval.md). The app never
searches with this index, though Postgres still updates it whenever a chunk is stored.

One index is created and nothing else changes: no column is added and no row is rewritten or
touched. It is an index on the expression to_tsvector('english', text), so the search vectors are
kept inside the index and not in a new column. Keyword queries must use exactly that expression
(eval/experiments/hybrid.py does), or Postgres cannot use the index.

Building it reads every chunk once and blocks writes to chunks for the few seconds that takes
(reads and searches keep working). Downgrade drops exactly this index; no data is lost, and
upgrading again rebuilds it.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

# Written out here, not imported, so this migration stays the same if the models change later.
INDEX_NAME = "ix_chunks_text_fts"
INDEX_EXPRESSION = "to_tsvector('english', text)"


def upgrade() -> None:
    op.create_index(
        INDEX_NAME, "chunks", [sa.text(INDEX_EXPRESSION)], unique=False, postgresql_using="gin"
    )


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="chunks")
