"""Database helpers. Run ``uv run python -m src.common.db`` to enable pgvector, and
``uv run python -m src.common.db set-web-password`` once to give the web app's login (role
rag_web, migration 0007) the password written in APP_DATABASE_URL.

The connection URL contains a password, so it is only read inside ``connect()`` and
``database_url()`` and is never printed or logged. Error output shows the exception type only,
not its message.
"""

import base64
import hashlib
import hmac
import os
import sys
from typing import Any

import psycopg
from psycopg import sql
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


# The web app's login (migration 0007) and the rules for its password.
WEB_ROLE = "rag_web"
MIN_WEB_PASSWORD_LENGTH = 16
SCRAM_ITERATIONS = 4096  # Postgres's own default
APP_DATABASE_URL_MISSING = (
    "APP_DATABASE_URL is not set. Add it to .env as "
    "postgresql://rag_web:A_PASSWORD_OF_ITS_OWN@127.0.0.1:5440/rag, then run the command again."
)


def web_password(settings: Settings) -> str:
    """The password in APP_DATABASE_URL, checked. Every error is plain words with no secret."""
    value = (
        settings.app_database_url.get_secret_value().strip() if settings.app_database_url else ""
    )
    if not value:
        raise MissingSettingError(APP_DATABASE_URL_MISSING)
    try:
        url = make_url(value)
    except Exception as exc:  # noqa: BLE001 - the message could hold the URL
        raise MissingSettingError("APP_DATABASE_URL is not a database address.") from exc
    if url.username != WEB_ROLE:
        raise MissingSettingError(f"APP_DATABASE_URL must log in as {WEB_ROLE}.")
    password = url.password or ""
    if "<" in password or ">" in password:
        raise MissingSettingError("APP_DATABASE_URL still holds a placeholder password.")
    if len(password) < MIN_WEB_PASSWORD_LENGTH:
        raise MissingSettingError(
            f"The password in APP_DATABASE_URL must be at least {MIN_WEB_PASSWORD_LENGTH} "
            "characters long."
        )
    # Postgres prepares non-ASCII passwords (SASLprep) before hashing; keeping to printable ASCII
    # makes the hash made here the one Postgres expects.
    if not all("!" <= c <= "~" for c in password):
        raise MissingSettingError(
            "The password in APP_DATABASE_URL must use printable ASCII characters and no spaces."
        )
    return password


def scram_verifier(
    password: str, salt: bytes | None = None, iterations: int = SCRAM_ITERATIONS
) -> str:
    """The SCRAM-SHA-256 form Postgres stores for a password (RFC 5802 and RFC 7677).

    Made here, so the password itself is never sent to the server or written in a statement."""
    salt = salt if salt is not None else os.urandom(16)
    salted = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
    stored_key = hashlib.sha256(client_key).digest()
    server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()

    def b64(data: bytes) -> str:
        return base64.b64encode(data).decode("ascii")

    return f"SCRAM-SHA-256${iterations}:{b64(salt)}${b64(stored_key)}:{b64(server_key)}"


def web_database_url(settings: Settings | None = None) -> URL:
    """The SQLAlchemy form of APP_DATABASE_URL, the web app's own login. It holds a password:
    never print. Refuses any login but rag_web, so the web app can never run as the owner."""
    settings = settings or get_settings()
    web_password(settings)  # the same checks as the setup command, in plain words
    value = settings.app_database_url.get_secret_value().strip()  # type: ignore[union-attr]
    return make_url(value).set(drivername="postgresql+psycopg")


def set_role_password(conn: psycopg.Connection, role: str, password: str) -> None:
    """Give an existing login role this password, sent only as its SCRAM hash."""
    if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is None:
        raise MissingSettingError(
            f"The role {role} does not exist yet. Run: uv run alembic upgrade head"
        )
    conn.execute(
        sql.SQL("ALTER ROLE {} PASSWORD {}").format(
            sql.Identifier(role), sql.Literal(scram_verifier(password))
        )
    )


def set_web_password() -> None:
    """Set the web app's login password from APP_DATABASE_URL, connected as the owner."""
    password = web_password(get_settings())
    with connect() as conn:
        set_role_password(conn, WEB_ROLE, password)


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


def main(argv: list[str] | None = None) -> int:
    args = argv or []
    if args == ["set-web-password"]:
        try:
            set_web_password()
        except MissingSettingError as exc:
            print(exc)
            return 2
        except Exception as exc:  # noqa: BLE001 - report only the type, never the message
            print(f"Could not set the password: {type(exc).__name__}")
            return 1
        print(f"The password of {WEB_ROLE} is set.")
        return 0
    if args:
        print("Usage: python -m src.common.db [set-web-password]")
        return 2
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
    sys.exit(main(sys.argv[1:]))
