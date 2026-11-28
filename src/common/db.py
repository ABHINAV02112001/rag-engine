"""Database helpers. Run ``uv run python -m src.common.db`` to enable pgvector.

The connection URL contains a password, so it is only read inside ``connect()`` and is
never printed or logged. Error output shows the exception type only, not its message.
"""

import sys

import psycopg

from src.common.config import get_settings


def connect() -> psycopg.Connection:
    """Open a connection using DATABASE_URL from the settings."""
    return psycopg.connect(get_settings().database_url.get_secret_value())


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
    except Exception as exc:  # noqa: BLE001 - report only the type, never the message
        print(f"Could not enable pgvector: {type(exc).__name__}")
        return 1
    print(f"pgvector {version} is enabled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
