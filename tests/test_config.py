from pathlib import Path

from src.common.config import Settings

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
