"""Application settings, read from environment variables and the local .env file.

Secrets are stored as ``SecretStr``, so printing or logging a ``Settings`` object
shows ``**********`` instead of the real value. Only call ``.get_secret_value()``
at the exact place a key is handed to a client library, and never log its result.

There is no built-in database address or password. The database URL must come from the
environment or the .env file, and code that needs it asks ``require_database_url()``, which
stops with a plain message when it is missing. Settings that need no database still load.
"""

from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DATABASE_URL_MISSING = (
    "DATABASE_URL is not set. The database address and password are not guessed any more. "
    "Copy .env.example to .env, put a password of your own in POSTGRES_PASSWORD and the same one "
    "in DATABASE_URL, then run the command again. (The DATABASE_URL environment variable "
    "works too.)"
)
DATABASE_URL_PLACEHOLDER = (
    "DATABASE_URL still contains the placeholder from .env.example (the part in angle brackets). "
    "Replace it with the real password you chose in POSTGRES_PASSWORD."
)


class MissingSettingError(RuntimeError):
    """A setting the command needs is missing. The message is plain words and holds no secret."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore variables in .env (or the environment) that this class does not declare,
        # instead of crashing on them.
        extra="ignore",
    )

    # Secrets are optional so the tests can run without real keys.
    openai_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    # The database URL contains a password, so it is treated as a secret too. It has no default:
    # use ``require_database_url()`` where the database is needed.
    database_url: SecretStr | None = None
    # The web app's own login (role rag_web, not a superuser). Its password is set in the database
    # from this value by ``uv run python -m src.common.db set-web-password``.
    app_database_url: SecretStr | None = None
    # Signs the web app's session tokens (HMAC-SHA-256). At least 32 characters.
    session_secret: SecretStr | None = None

    # Tracing: read only by eval/trace_check.py. The app never traces, whatever is set here.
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

    @field_validator("openai_api_key", "langsmith_api_key", mode="before")
    @classmethod
    def blank_key_is_no_key(cls, value: object) -> object:
        """``OPENAI_API_KEY=`` with nothing after it, as in .env.example, means "not set"."""
        return None if isinstance(value, str) and not value.strip() else value

    def require_database_url(self) -> str:
        """The database URL, or a plain-language error if it is missing or still a placeholder.

        The error never contains the URL: it may hold a password."""
        value = self.database_url.get_secret_value().strip() if self.database_url else ""
        if not value:
            raise MissingSettingError(DATABASE_URL_MISSING)
        if "<" in value and ">" in value:  # the example file's "<same password as above>"
            raise MissingSettingError(DATABASE_URL_PLACEHOLDER)
        return value


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them."""
    return Settings()
