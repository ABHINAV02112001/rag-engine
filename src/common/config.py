"""Application settings, read from environment variables and the local .env file.

Secrets are stored as ``SecretStr``, so printing or logging a ``Settings`` object
shows ``**********`` instead of the real value. Only call ``.get_secret_value()``
at the exact place a key is handed to a client library, and never log its result.
"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore variables in .env (or the environment) that this class does not declare,
        # instead of crashing on them.
        extra="ignore",
    )

    # Secrets are optional so tests and CI can run without real keys.
    openai_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    # The database URL contains a password, so it is treated as a secret too.
    database_url: SecretStr = SecretStr("postgresql://rag:rag@127.0.0.1:5440/rag")

    langsmith_tracing: bool = False
    langsmith_project: str = "rag-engine"
    # Leave empty for the US server. EU or self-hosted accounts set their own server address.
    langsmith_endpoint: str | None = None

    # The eval judge: a small, cheap model that grades answers. Not used unless --judge is given.
    judge_model: str = "gpt-6-luna"
    judge_reasoning_effort: str = "none"

    # The model that writes answers: a stronger tier than the judge, so the judge is not
    # grading its own tier's work.
    answer_model: str = "gpt-6.1-terra"
    answer_reasoning_effort: str = "none"


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them."""
    return Settings()
