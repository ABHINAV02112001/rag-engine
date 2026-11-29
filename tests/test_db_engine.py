from pydantic import SecretStr

from src.common.config import Settings
from src.common.db import database_url, make_engine, make_session_factory

PASSWORD = "SECRETPW-not-real"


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
