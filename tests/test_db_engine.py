from pathlib import Path

import pytest
from pydantic import SecretStr

import src.common.db as db_module
from src.common.config import MissingSettingError, Settings
from src.common.db import database_url, make_engine, make_session_factory

PASSWORD = "SECRETPW-not-real"
REPO_ROOT = Path(__file__).resolve().parents[1]


def settings() -> Settings:
    url = f"postgresql://someone:{PASSWORD}@db.example.invalid:1234/mydb"
    return Settings(_env_file=None, database_url=SecretStr(url))


def test_the_url_uses_the_psycopg_driver_and_keeps_the_rest() -> None:
    url = database_url(settings())
    assert url.drivername == "postgresql+psycopg"
    assert (url.username, url.host, url.port, url.database) == (
        "someone",
        "db.example.invalid",
        1234,
        "mydb",
    )


def test_the_password_is_hidden_in_every_printed_form_of_the_engine() -> None:
    engine = make_engine(database_url(settings()))
    assert PASSWORD not in repr(engine)
    assert PASSWORD not in repr(engine.url)
    assert PASSWORD not in engine.url.render_as_string(hide_password=True)


def test_making_an_engine_does_not_connect() -> None:
    # The host does not exist, so any connection attempt would fail. Building the engine is fine.
    engine = make_engine(database_url(settings()))
    assert engine.dialect.name == "postgresql"
    engine.dispose()


def test_a_custom_url_can_be_given() -> None:
    engine = make_engine("postgresql+psycopg://u:p@localhost:1/other")
    assert engine.url.database == "other"
    engine.dispose()


def test_connections_have_a_timeout_so_a_dead_database_cannot_hang_a_command(
    monkeypatch,
) -> None:
    import src.common.db as db_module

    seen: list[dict] = []
    monkeypatch.setattr(db_module, "create_engine", lambda url, **kw: seen.append(kw))
    make_engine("postgresql+psycopg://u:p@localhost:1/x")
    make_engine("postgresql+psycopg://u:p@localhost:1/x", connect_args={"connect_timeout": 2})
    assert seen[0]["connect_args"] == {"connect_timeout": db_module.CONNECT_TIMEOUT_SECONDS}
    assert seen[1]["connect_args"] == {"connect_timeout": 2}  # a caller can choose its own
    assert 1 <= db_module.CONNECT_TIMEOUT_SECONDS <= 30


def test_sessions_keep_values_readable_after_commit() -> None:
    engine = make_engine("postgresql+psycopg://u:p@localhost:1/other")
    factory = make_session_factory(engine)
    assert factory.kw["expire_on_commit"] is False
    engine.dispose()


# --- no database address: every way in stops with the same plain message ----------------------


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings with no DATABASE_URL, used wherever the code asks for settings."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    empty = Settings(_env_file=None, openai_api_key=SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(db_module, "get_settings", lambda: empty)
    return empty


def test_building_the_url_without_a_database_address_stops_with_the_plain_message(
    no_database,
) -> None:
    with pytest.raises(MissingSettingError, match="DATABASE_URL is not set"):
        database_url()


def test_making_an_engine_without_a_database_address_stops_before_connecting(no_database) -> None:
    with pytest.raises(MissingSettingError, match="DATABASE_URL is not set"):
        make_engine()


def test_connecting_without_a_database_address_stops_with_the_plain_message(no_database) -> None:
    with pytest.raises(MissingSettingError, match="DATABASE_URL is not set"):
        db_module.connect()


def test_a_url_given_directly_does_not_need_the_setting(no_database) -> None:
    engine = make_engine("postgresql+psycopg://u:p@localhost:1/other")
    assert engine.url.database == "other"
    engine.dispose()


def test_the_pgvector_command_prints_the_plain_message(no_database, capsys) -> None:
    assert db_module.main() == 2
    out = capsys.readouterr().out
    assert "DATABASE_URL is not set" in out and "SettingsError" not in out


def test_alembic_stops_with_the_plain_message_instead_of_a_traceback(no_database) -> None:
    from alembic import command
    from alembic.config import Config

    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    with pytest.raises(SystemExit) as info:  # a plain exit with the message, not a stack trace
        command.current(config)
    assert "DATABASE_URL is not set" in str(info.value)
