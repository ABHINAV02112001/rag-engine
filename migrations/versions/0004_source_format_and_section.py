"""Add the file format of each document and the section path of each chunk.

Two columns are added and nothing else changes:
  * documents.source_format: "pdf", "markdown", "text", "html" or "docx". Every existing document
    is a PDF, and the default says so. The default is a constant, so Postgres does not rewrite
    any existing row.
  * chunks.section: the headings a chunk sits under, outermost first (for example
    {"Annual report", "Results"}). NULL for every existing chunk and for PDF chunks, which are
    cited by page.

The vectors, the page numbers and every other column are not touched. Downgrade removes exactly
these two columns and the rule on the first one. For documents that are not PDFs the section
paths are lost; nothing else is.

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

# Written out here, not imported, so this migration stays the same if the models change later.
SOURCE_FORMAT_RULE = "source_format IN ('pdf', 'markdown', 'text', 'html', 'docx')"


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("source_format", sa.Text(), server_default="pdf", nullable=False),
    )
    op.create_check_constraint("ck_documents_source_format", "documents", SOURCE_FORMAT_RULE)
    op.add_column("chunks", sa.Column("section", sa.ARRAY(sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("chunks", "section")
    op.drop_constraint("ck_documents_source_format", "documents", type_="check")
    op.drop_column("documents", "source_format")
