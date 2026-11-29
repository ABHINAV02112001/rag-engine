"""Add text counts to documents: characters parsed, characters removed by cleaning, empty pages.

Only the documents table changes. The three columns are added empty (NULL) and without a
default, so Postgres does not rewrite any existing row, and the chunks table and its vectors are
not touched at all. Downgrade removes exactly these columns and the rule, nothing else.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

COLUMNS = ("characters_parsed", "characters_removed", "pages_without_text")

# Written out here, not imported, so this migration stays the same if the models change later.
TEXT_COUNTS_RULE = (
    "(characters_removed IS NULL OR "
    "(characters_removed >= 0 AND characters_removed <= characters_parsed)) AND "
    "(pages_without_text IS NULL OR "
    "(pages_without_text >= 0 AND pages_without_text <= page_count))"
)


def upgrade() -> None:
    for column in COLUMNS:
        op.add_column("documents", sa.Column(column, sa.Integer(), nullable=True))
    op.create_check_constraint("ck_documents_text_counts", "documents", TEXT_COUNTS_RULE)


def downgrade() -> None:
    op.drop_constraint("ck_documents_text_counts", "documents", type_="check")
    for column in reversed(COLUMNS):
        op.drop_column("documents", column)
