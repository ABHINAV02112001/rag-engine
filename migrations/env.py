"""Alembic environment: connects with the project settings and knows the table definitions.

The database URL holds a password. It comes from the settings, or from
``config.attributes["url"]`` when a test supplies one, and is never printed.
"""

from alembic import context
from sqlalchemy import pool

from src.common.config import MissingSettingError
from src.common.db import make_engine
from src.common.models import Base

config = context.config
target_metadata = Base.metadata


def run_migrations_online() -> None:
    try:
        engine = make_engine(config.attributes.get("url"), poolclass=pool.NullPool)
    except MissingSettingError as exc:
        raise SystemExit(str(exc)) from None  # the plain message, not a stack trace
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    raise RuntimeError("Offline migrations are not supported. Run against the database.")
run_migrations_online()
