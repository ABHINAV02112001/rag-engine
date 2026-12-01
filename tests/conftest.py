"""Shared test fixtures: throwaway databases for the tests that need Postgres.

Each test file that asks for ``db_url`` gets its own temporary database, created next to the real
one, migrated with Alembic and dropped afterwards. Tests never touch the real database. If
Postgres is not running, or DATABASE_URL is not set (there is no built-in address), those tests
are skipped. The server address and login come from the environment or the .env file, as for
the application: they are only used to create and drop these throwaway databases.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from src.common.config import MissingSettingError
from src.common.db import database_url, make_engine

REPO_ROOT = Path(__file__).resolve().parents[1]


def alembic_config(url: URL) -> Config:
    """Alembic settings that point at a given database instead of the real one."""
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    config.attributes["url"] = url
    return config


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
