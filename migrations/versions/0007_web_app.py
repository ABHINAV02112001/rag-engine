"""The web app's tables and its own database login.

Three new tables, which hold no document text:

- ``web_sessions``: one row per anonymous session, keyed by its workspace id (``web-`` and 32 hex
  characters), with its expiry, the hashed network address that opened it (kept for an hour) and
  what it has used of its quotas;
- ``ingest_jobs``: one row per upload, with its status, its progress in pages and a plain error;
- ``web_spend``: the spend ledger. A row is a reservation (``spent_usd`` empty) until it is
  settled. It has no foreign key, so the spend outlives the session it was made for.

The login role ``rag_web`` is created without a password (a one-time setup command sets it from
.env), is not a superuser, has no BYPASSRLS, and is a member of ``rag_app``, so the row-level
security of migration 0006 binds every query it makes. On top of that, one more pair of
restrictive policies per secured table bounds any session that logged in as ``rag_web``, even
after it switches to ``rag_app``: it sees only ``web-`` workspaces, and it may write or delete
only a session's own workspace (``web-`` and 32 hex characters), never the sample's. The test is
on ``session_user``, which a login that is not a superuser cannot change. For every other login
the restrictive policies hold trivially, so nothing that runs today changes.

No existing row is rewritten or touched. Downgrade drops the three tables and the restrictive
policies. It keeps the role and its membership: both belong to the whole server, not to one
database, and other databases on the same server (the test databases) may still use them.

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# Written out here, not imported, so this migration stays the same if the code changes later.
WEB_ROLE = "rag_web"
SCOPED_ROLE = "rag_app"
ATTRIBUTES = "LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE INHERIT"
SECURED_TABLES = ("documents", "chunks", "embedding_cache")
SESSION_WORKSPACE = "^web-[0-9a-f]{32}$"
NOT_WEB = f"session_user <> '{WEB_ROLE}'"
SEEN = f"({NOT_WEB} OR workspace_id LIKE 'web-%')"
OWN = f"({NOT_WEB} OR workspace_id ~ '{SESSION_WORKSPACE}')"
WEB_POLICY = "web_login_reads_web_only"
WEB_DELETE_POLICY = "web_login_deletes_own_only"
JOB_STATUSES = ("queued", "running", "done", "failed")
SPEND_KINDS = ("embedding", "answer", "total_reset")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "web_sessions",
        sa.Column("workspace_id", sa.Text(), nullable=False),
        _created_at(),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("address_hash", sa.Text(), nullable=True),
        sa.Column("files_used", sa.Integer(), server_default="0", nullable=False),
        sa.Column("pdf_pages_used", sa.Integer(), server_default="0", nullable=False),
        sa.Column("tokens_used", sa.Integer(), server_default="0", nullable=False),
        sa.Column("questions_used", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_question_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("workspace_id", name="pk_web_sessions"),
        sa.CheckConstraint(
            f"workspace_id ~ '{SESSION_WORKSPACE}'", name="ck_web_sessions_workspace"
        ),
        sa.CheckConstraint("expires_at > created_at", name="ck_web_sessions_expiry"),
        sa.CheckConstraint(
            "files_used >= 0 AND pdf_pages_used >= 0 AND tokens_used >= 0 AND questions_used >= 0",
            name="ck_web_sessions_counts",
        ),
    )
    op.create_index("ix_web_sessions_expires_at", "web_sessions", ["expires_at"])
    op.create_table(
        "ingest_jobs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("workspace_id", sa.Text(), nullable=False),
        sa.Column("file_name", sa.Text(), nullable=False),  # display text only, never a path
        sa.Column("status", sa.Text(), server_default="queued", nullable=False),
        sa.Column("pages_total", sa.Integer(), nullable=True),
        sa.Column("pages_done", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error", sa.Text(), nullable=True),  # a plain reason, never file text
        _created_at(),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_ingest_jobs"),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["web_sessions.workspace_id"],
            ondelete="CASCADE",
            name="fk_ingest_jobs_session",
        ),
        sa.CheckConstraint(_in("status", JOB_STATUSES), name="ck_ingest_jobs_status"),
        sa.CheckConstraint(
            "pages_done >= 0 AND (pages_total IS NULL OR pages_done <= pages_total)",
            name="ck_ingest_jobs_pages",
        ),
    )
    op.create_index("ix_ingest_jobs_workspace", "ingest_jobs", ["workspace_id"])
    op.create_table(
        "web_spend",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("workspace_id", sa.Text(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reserved_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("spent_usd", sa.Numeric(12, 6), nullable=True),  # empty while open
        _created_at(),
        sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_web_spend"),
        sa.CheckConstraint(_in("kind", SPEND_KINDS), name="ck_web_spend_kind"),
        sa.CheckConstraint(
            "reserved_usd >= 0 AND (spent_usd IS NULL OR spent_usd >= 0)",
            name="ck_web_spend_amounts",
        ),
        sa.CheckConstraint(
            "(spent_usd IS NULL) = (settled_at IS NULL)", name="ck_web_spend_settled"
        ),
    )
    op.create_index("ix_web_spend_created_at", "web_spend", ["created_at"])

    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{WEB_ROLE}') THEN
                CREATE ROLE {WEB_ROLE} {ATTRIBUTES};
            END IF;
        END
        $$
        """
    )
    # A role made earlier by someone else must still not be able to skip the policies. No
    # PASSWORD clause: an existing password is left as it is, and none is ever written here.
    op.execute(f"ALTER ROLE {WEB_ROLE} {ATTRIBUTES}")
    op.execute(f"GRANT {SCOPED_ROLE} TO {WEB_ROLE}")
    for table in ("web_sessions", "ingest_jobs", "web_spend"):
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO {WEB_ROLE}")
    for sequence in ("ingest_jobs_id_seq", "web_spend_id_seq"):
        op.execute(f"GRANT USAGE, SELECT ON SEQUENCE {sequence} TO {WEB_ROLE}")
    for table in SECURED_TABLES:
        op.execute(
            f"CREATE POLICY {WEB_POLICY} ON {table} AS RESTRICTIVE FOR ALL "
            f"USING {SEEN} WITH CHECK {OWN}"
        )
        op.execute(
            f"CREATE POLICY {WEB_DELETE_POLICY} ON {table} AS RESTRICTIVE FOR DELETE USING {OWN}"
        )


def downgrade() -> None:
    for table in SECURED_TABLES:
        op.execute(f"DROP POLICY {WEB_DELETE_POLICY} ON {table}")
        op.execute(f"DROP POLICY {WEB_POLICY} ON {table}")
    op.drop_table("web_spend")
    op.drop_table("ingest_jobs")
    op.drop_table("web_sessions")
