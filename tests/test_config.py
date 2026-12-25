from pathlib import Path

import pytest

from src.common.config import MissingSettingError, Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_OPENAI = "sk-test-not-a-real-key"
FAKE_LANGSMITH = "ls-test-not-a-real-key"
FAKE_DB_PASSWORD = "hunter2-not-real"


def write_env(tmp_path: Path, text: str) -> Path:
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    return env_file


def test_loads_values_from_env_file(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path,
        f"OPENAI_API_KEY={FAKE_OPENAI}\nLANGSMITH_PROJECT=demo\nLANGSMITH_TRACING=true\n",
    )
    settings = Settings(_env_file=env_file)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == FAKE_OPENAI
    assert settings.langsmith_project == "demo"
    assert settings.langsmith_tracing is True


def test_a_blank_key_counts_as_no_key(tmp_path: Path, monkeypatch) -> None:
    """.env.example leaves the keys blank: a copy of it must read as "not set"."""
    for name in ("OPENAI_API_KEY", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for blank in ("", "   ", '""'):
        env_file = write_env(tmp_path, f"OPENAI_API_KEY={blank}\nLANGSMITH_API_KEY={blank}\n")
        settings = Settings(_env_file=env_file)
        assert settings.openai_api_key is None and settings.langsmith_api_key is None


def test_ignores_extra_variables(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, "SOMETHING_UNRELATED=1\nANOTHER_ONE=two\n")
    settings = Settings(_env_file=env_file)  # must not raise
    assert not hasattr(settings, "something_unrelated")


def test_secrets_never_appear_in_repr_or_str(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path,
        f"OPENAI_API_KEY={FAKE_OPENAI}\n"
        f"LANGSMITH_API_KEY={FAKE_LANGSMITH}\n"
        f"DATABASE_URL=postgresql://rag:{FAKE_DB_PASSWORD}@localhost:5432/rag\n",
    )
    settings = Settings(_env_file=env_file)
    shown = repr(settings) + str(settings) + str(settings.model_dump())
    for secret in (FAKE_OPENAI, FAKE_LANGSMITH, FAKE_DB_PASSWORD):
        assert secret not in shown


def test_secrets_are_not_in_json_dump(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, f"OPENAI_API_KEY={FAKE_OPENAI}\n")
    settings = Settings(_env_file=env_file)
    assert FAKE_OPENAI not in settings.model_dump_json()


def test_missing_keys_do_not_crash(tmp_path: Path) -> None:
    settings = Settings(_env_file=write_env(tmp_path, ""))
    assert settings.openai_api_key is None


# --- the database address has no default ---------------------------------------------------------
#
# The code used to fall back to a built-in address with the password "rag". A missing DATABASE_URL
# now stops with a plain message instead, wherever the database is needed.


@pytest.fixture
def no_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """A computer where DATABASE_URL is not set in the environment."""
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_there_is_no_built_in_database_address_or_password(no_database_url) -> None:
    assert Settings(_env_file=None).database_url is None
    source = (REPO_ROOT / "src" / "common" / "config.py").read_text(encoding="utf-8")
    assert "postgresql://" not in source and "rag:rag" not in source


def test_a_missing_database_url_gives_a_plain_message(no_database_url) -> None:
    with pytest.raises(MissingSettingError) as info:
        Settings(_env_file=None).require_database_url()
    message = str(info.value)
    assert "DATABASE_URL is not set" in message
    assert ".env.example" in message and ".env" in message
    assert "rag:rag" not in message


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_database_url_counts_as_missing(tmp_path: Path, no_database_url, value) -> None:
    settings = Settings(_env_file=write_env(tmp_path, f"DATABASE_URL={value}\n"))
    with pytest.raises(MissingSettingError, match="DATABASE_URL is not set"):
        settings.require_database_url()


def test_the_placeholder_from_the_example_file_is_refused_without_echoing_it(
    tmp_path: Path, no_database_url
) -> None:
    url = "postgresql://rag:<same password as above>@127.0.0.1:5440/rag"
    settings = Settings(_env_file=write_env(tmp_path, f"DATABASE_URL={url}\n"))
    with pytest.raises(MissingSettingError) as info:
        settings.require_database_url()
    assert "placeholder" in str(info.value) and "same password" not in str(info.value)


def test_a_real_looking_database_url_is_returned_as_it_is(tmp_path: Path, no_database_url) -> None:
    url = f"postgresql://rag:{FAKE_DB_PASSWORD}@127.0.0.1:5440/rag"
    settings = Settings(_env_file=write_env(tmp_path, f"DATABASE_URL={url}\n"))
    assert settings.require_database_url() == url
    assert FAKE_DB_PASSWORD not in repr(settings)


def test_the_database_url_can_come_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql://rag:{FAKE_DB_PASSWORD}@localhost:5440/rag")
    settings = Settings(_env_file=None)
    assert FAKE_DB_PASSWORD in settings.require_database_url()


def test_settings_that_need_no_database_still_load_without_one(
    tmp_path: Path, no_database_url
) -> None:
    settings = Settings(_env_file=write_env(tmp_path, f"OPENAI_API_KEY={FAKE_OPENAI}\n"))
    assert settings.openai_api_key is not None  # only asking for the database address fails
