"""Shared test fixtures: throwaway databases for the tests that need Postgres.

Each test file that asks for ``db_url`` gets its own temporary database, created next to the real
one, migrated with Alembic and dropped afterwards. Tests never touch the real database. If
Postgres is not running, or DATABASE_URL is not set (there is no built-in address), those tests
are skipped. The server address and login come from the environment or the .env file, as for
the application: they are only used to create and drop these throwaway databases.
"""

import importlib.util
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, event, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from src.common.config import MissingSettingError
from src.common.db import WEB_ROLE, database_url, make_engine

REPO_ROOT = Path(__file__).resolve().parents[1]


def alembic_config(url: URL) -> Config:
    """Alembic settings that point at a given database instead of the real one."""
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    config.attributes["url"] = url
    return config


# The packages only some tests need, and the optional group that installs each.
OPTIONAL_PACKAGES = {
    "docling": "bakeoff",
    "docling_core": "bakeoff",
    "PIL": "bakeoff",
    "pymupdf": "bakeoff",
    "pymupdf4llm": "bakeoff",
    "psutil": "reranker",
    "torch": "reranker",
    "transformers": "reranker",
}


def needs_package(name: str) -> None:
    """Skip the test, saying why in plain words, if an optional package is not installed."""
    if importlib.util.find_spec(name) is None:  # looks for it without importing it
        group = OPTIONAL_PACKAGES[name]
        pytest.skip(f"needs {name}, an optional package (uv sync --group {group})")


@contextmanager
def temporary_database(migrate: bool = True) -> Iterator[URL]:
    """Create a throwaway database, optionally migrated, and drop it afterwards."""
    try:
        server = database_url().render_as_string(hide_password=False).replace("+psycopg", "", 1)
    except MissingSettingError as exc:
        pytest.skip(f"no database to test against: {exc}")  # the message holds no secret
    try:
        admin = psycopg.connect(server, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (start it with: docker compose up -d)")
    name = f"rag_test_{uuid.uuid4().hex[:12]}"
    admin.execute(f'CREATE DATABASE "{name}"')
    url = database_url().set(database=name)
    try:
        if migrate:
            command.upgrade(alembic_config(url), "head")
        yield url
    finally:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.close()


@pytest.fixture(scope="module")
def db_url() -> Iterator[URL]:
    with temporary_database() as url:
        yield url


@pytest.fixture(scope="module")
def engine(db_url: URL) -> Iterator[Engine]:
    eng = make_engine(db_url)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """A session on an empty database: both tables are emptied before every test."""
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
    with Session(engine, expire_on_commit=False) as s:
        yield s


# --- the web app: its own login, and no network ------------------------------------------

# The session workspace the web app tests use ("web-" and 32 hex characters).
WEB_TEST_WORKSPACE = "web-" + "a" * 32


@pytest.fixture
def no_network(monkeypatch) -> None:
    """Point every OpenAI client at a closed local port, so nothing can leave the machine."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")


@pytest.fixture
def owner(engine: Engine) -> Engine:
    """The database owner, for setting up and checking. Every test starts from empty tables."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE chunks, documents, embedding_cache, ingest_jobs, web_sessions, web_spend "
                "RESTART IDENTITY CASCADE"
            )
        )
        conn.execute(
            text(
                "INSERT INTO web_sessions (workspace_id, expires_at) "
                "VALUES (:w, now() + interval '1 day')"
            ),
            {"w": WEB_TEST_WORKSPACE},
        )
    return engine


@pytest.fixture(scope="module")
def web_engine(db_url: URL) -> Iterator[Engine]:
    """Connections that act as the web app's login, rag_web."""
    eng = make_engine(db_url)

    @event.listens_for(eng, "connect")
    def as_web_login(dbapi_connection, _record) -> None:
        with dbapi_connection.cursor() as cursor:
            cursor.execute(f"SET SESSION AUTHORIZATION {WEB_ROLE}")
        dbapi_connection.commit()

    yield eng
    eng.dispose()


@pytest.fixture
def web_factory(owner: Engine, web_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(web_engine, expire_on_commit=False)
