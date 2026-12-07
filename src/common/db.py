"""Database helpers. Run ``uv run python -m src.common.db`` to enable pgvector.

The connection URL contains a password, so it is only read inside ``connect()`` and
``database_url()`` and is never printed or logged. Error output shows the exception type only,
not its message.
"""

import sys
from typing import Any

import psycopg
from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from src.common.config import MissingSettingError, Settings, get_settings

# Without a limit, a database that is down can leave a command waiting for minutes on Windows.
CONNECT_TIMEOUT_SECONDS = 10


def connect() -> psycopg.Connection:
    """Open a connection using DATABASE_URL from the settings (a plain error if it is missing)."""
    return psycopg.connect(
        get_settings().require_database_url(), connect_timeout=CONNECT_TIMEOUT_SECONDS
    )


def database_url(settings: Settings | None = None) -> URL:
    """The SQLAlchemy form of DATABASE_URL (psycopg driver). It holds the password: never print.

    Raises MissingSettingError, in plain words, if DATABASE_URL is not set."""
    settings = settings or get_settings()
    return make_url(settings.require_database_url()).set(drivername="postgresql+psycopg")


def make_engine(url: str | URL | None = None, **kwargs: Any) -> Engine:
    """An engine for the configured database, or for ``url`` if given. Connects only when used."""
    kwargs.setdefault("connect_args", {"connect_timeout": CONNECT_TIMEOUT_SECONDS})
    return create_engine(url if url is not None else database_url(), **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Sessions that keep loaded values readable after a commit."""
    return sessionmaker(engine, expire_on_commit=False)


# Row-level security (migration 0006): the role the policies bind, and the per-transaction setting
# they compare each row's workspace_id with.
SCOPED_ROLE = "rag_app"
WORKSPACE_SETTING = "app.workspace_id"


def scope_to_workspace(session: Session, workspace_id: str) -> None:
    """Bind the rest of the session's current transaction to one workspace.

    Switches to the role rag_app, which row-level security binds, and sets app.workspace_id, so
    every later statement in the transaction sees and writes only that workspace's rows in
    documents, chunks and embedding_cache. Both end when the transaction ends (commit or
    rollback). The filters on workspace_id in the queries stay as well; this is a second guard.
    """
    if not workspace_id:
        raise ValueError("workspace_id is required")
    session.execute(text(f"SET LOCAL ROLE {SCOPED_ROLE}"))
    session.execute(select(func.set_config(WORKSPACE_SETTING, workspace_id, True)))


def enable_pgvector() -> str:
    """Enable the pgvector extension (safe to repeat) and return its version."""
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    if row is None:
        raise RuntimeError("pgvector extension is not installed")
    return str(row[0])


def main() -> int:
    try:
        version = enable_pgvector()
    except MissingSettingError as exc:
        print(exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - report only the type, never the message
        print(f"Could not enable pgvector: {type(exc).__name__}")
        return 1
    print(f"pgvector {version} is enabled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
