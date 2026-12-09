"""Allow "csv" as a document's file format.

One rule changes and nothing else: the check on documents.source_format also accepts "csv". A
CSV is cited, like the other formats without pages, by the existing chunks.section column
(its file name and row range), so no column is added. No row is rewritten.

Downgrade puts the earlier rule back. It refuses, in plain words, while any CSV document is
stored, because the earlier rule would not hold for it: delete those documents first.

Revision ID: 0008
Revises: 0007
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

# Written out here, not imported, so this migration stays the same if the models change later.
RULE_BEFORE = "source_format IN ('pdf', 'markdown', 'text', 'html', 'docx')"
RULE_AFTER = "source_format IN ('pdf', 'markdown', 'text', 'html', 'docx', 'csv')"
NAME = "ck_documents_source_format"


def upgrade() -> None:
    op.drop_constraint(NAME, "documents", type_="check")
    op.create_check_constraint(NAME, "documents", RULE_AFTER)


def downgrade() -> None:
    stored = op.get_bind().scalar(
        sa.text("SELECT count(*) FROM documents WHERE source_format = 'csv'")
    )
    if stored:
        raise RuntimeError(
            f"{stored} CSV documents are stored; delete them before going below revision 0008."
        )
    op.drop_constraint(NAME, "documents", type_="check")
    op.create_check_constraint(NAME, "documents", RULE_BEFORE)
