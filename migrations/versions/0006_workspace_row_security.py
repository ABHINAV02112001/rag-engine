"""Row-level security on documents, chunks and embedding_cache, per workspace.

Creates the role rag_app if it does not exist (no login, not a superuser, no BYPASSRLS) and gives
it read and write on the three tables and their id sequences. Row-level security is enabled and
forced on all three, with one policy each: a row is visible, and may be written, only when its
workspace_id equals the per-transaction setting app.workspace_id. With the setting missing, no row
matches.

The policy binds only roles that are not superusers. The code switches to rag_app inside a scoped
transaction (``scope_to_workspace`` in src/common/db.py); a connection that stays a superuser, or
has BYPASSRLS, is not bound by it. The filters on workspace_id in the code stay as they are.

No row is rewritten or touched. Downgrade drops the policies, turns row-level security off and
takes back the grants. It keeps the role: a role belongs to the whole server, not to one
database, and other databases on the same server (the test databases) may still use it.

Revision ID: 0006
Revises: 0005
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

# Written out here, not imported, so this migration stays the same if the code changes later.
ROLE = "rag_app"
SETTING = "app.workspace_id"
POLICY = "workspace_isolation"
TABLES = ("documents", "chunks", "embedding_cache")
SEQUENCES = ("documents_id_seq", "chunks_id_seq")
RULE = f"workspace_id = current_setting('{SETTING}', true)"


def upgrade() -> None:
    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{ROLE}') THEN
                CREATE ROLE {ROLE} NOLOGIN NOSUPERUSER NOBYPASSRLS;
            END IF;
        END
        $$
        """
    )
    # A role made earlier by someone else must still not be able to log in or skip the policy.
    op.execute(f"ALTER ROLE {ROLE} NOLOGIN NOSUPERUSER NOBYPASSRLS")
    op.execute(f"GRANT USAGE ON SCHEMA public TO {ROLE}")
    for table in TABLES:
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO {ROLE}")
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY {POLICY} ON {table} FOR ALL USING ({RULE}) WITH CHECK ({RULE})")
    for sequence in SEQUENCES:
        op.execute(f"GRANT USAGE, SELECT ON SEQUENCE {sequence} TO {ROLE}")


def downgrade() -> None:
    for sequence in SEQUENCES:
        op.execute(f"REVOKE ALL ON SEQUENCE {sequence} FROM {ROLE}")
    for table in TABLES:
        op.execute(f"DROP POLICY {POLICY} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
        op.execute(f"REVOKE ALL ON {table} FROM {ROLE}")
    op.execute(f"REVOKE USAGE ON SCHEMA public FROM {ROLE}")
