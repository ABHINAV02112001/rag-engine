import psycopg
import pytest

from src.common.config import MissingSettingError
from src.common.db import connect, enable_pgvector


@pytest.fixture(scope="module")
def database_available() -> None:
    """Skip these tests when there is no database address, or the local database is not running."""
    try:
        with connect():
            pass
    except MissingSettingError as exc:
        pytest.skip(f"no database to test against: {exc}")  # the message holds no secret
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (start it with: docker compose up -d)")


def test_enable_pgvector_returns_a_version(database_available: None) -> None:
    version = enable_pgvector()
    assert version[0].isdigit()


def test_enable_pgvector_is_repeatable(database_available: None) -> None:
    assert enable_pgvector() == enable_pgvector()
