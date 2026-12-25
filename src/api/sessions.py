"""Anonymous sessions, quotas, the global spend caps and the retention sweep of the web app.

Fixed in eval/notes/web-app.md ("The web app: decisions and fixed settings"):

- **Sessions.** The server makes a workspace id (``web-`` and a random 128-bit token) and hands
  the visitor a token signed with HMAC-SHA-256 under SESSION_SECRET, carried in a header. The
  signature, the expiry and the session's row are checked on every request. A workspace id is
  never taken from a request. The visitor's network address is kept only as a keyed hash, for
  one hour, for the limit on new sessions.
- **Quotas.** Per session: 5 files, 500 PDF pages, 1,000,000 tokens, 30 questions, one question
  every 3 seconds, one upload job at a time. Per address: 5 new sessions an hour. Every check
  runs before anything is spent, with the session's row locked, so two requests cannot both
  pass a limit that only one of them fits.
- **The global caps.** $1.00 a day (UTC) and $15.00 in all. Before every paid call, in one
  transaction that locks the spend ledger, the call goes ahead only if the day's settled spend
  plus every open reservation plus this call's worst case stays within the daily cap, and the
  spend since the last manual reset plus every open reservation plus the worst case stays within
  the total cap. The worst case is then recorded as a reservation. After the call it is replaced
  by the cost the reply reports; if the call fails or times out it is kept as spent. A
  reservation left open by a stopped process is settled as spent when the API starts, and by
  the sweep once it is older than the call's time limit plus five minutes.
- **The sweep.** At start-up and every 10 minutes: settle stale reservations, forget addresses
  older than an hour, then delete every expired session's documents, chunks and cache rows, and
  after them its job and session rows. The spend ledger is kept. A session whose upload is
  still being processed is skipped until a later round.
- **The visitor's delete.** At once, with the sweep's own delete; or, while an upload is in
  progress, the session is ended at once and left to the sweep (``delete_session``).

Every function takes the time as ``now`` (UTC), so tests can use a fake clock. Nothing here logs
a workspace's text, a question or an address.
"""

import base64
import hashlib
import hmac
import json
import logging
import math
import re
import secrets
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from src.common.config import MissingSettingError, Settings
from src.common.db import scope_to_workspace
from src.common.models import (
    SESSION_WORKSPACE_PATTERN,
    Chunk,
    Document,
    EmbeddingCacheEntry,
    IngestJob,
    WebSession,
    WebSpend,
)
from src.generation.llm import MAX_ANSWER_TOKENS, PRICES_PER_MILLION, LLMResult
from src.ingestion.chunking import Encoder
from src.ingestion.embedder import EmbeddingResult

log = logging.getLogger(__name__)

# --- the fixed settings ------------------------------------------------------------------------

SESSION_LIFETIME = timedelta(hours=24)
ADDRESS_WINDOW = timedelta(hours=1)
MAX_SESSIONS_PER_ADDRESS = 5
MAX_FILES = 5
MAX_SESSION_PDF_PAGES = 500
MAX_SESSION_TOKENS = 1_000_000
MAX_QUESTIONS = 30
QUESTION_INTERVAL = timedelta(seconds=3)
DAILY_CAP_USD = Decimal("1.00")
TOTAL_CAP_USD = Decimal("15.00")
CALL_TIME_LIMIT = timedelta(seconds=120)  # the clients' own time limit (embedder, answer model)
STALE_AFTER = CALL_TIME_LIMIT + timedelta(minutes=5)
SWEEP_EVERY = timedelta(minutes=10)
SAMPLE_WORKSPACE = "web-sample"
MIN_SECRET_LENGTH = 32

# Prices: text-embedding-3-small $0.02 per million tokens; the answer model $1.00 per million
# input and $5.00 per million output tokens, with its output capped at 600 tokens.
EMBEDDING_USD_PER_TOKEN = Decimal("0.02") / 1_000_000
ANSWER_MODEL = "gpt-6.1-terra"
ANSWER_INPUT_USD_PER_TOKEN = Decimal("1.00") / 1_000_000
ANSWER_OUTPUT_USD_PER_TOKEN = Decimal("5.00") / 1_000_000
MAX_ANSWER_OUTPUT_TOKENS = MAX_ANSWER_TOKENS

SESSION_ENDED = "Your session has ended. Reload the page to start a new one."
NO_SESSION = "There is no session. Reload the page to start one."
DAILY_CAP_REACHED = "The demo has reached its spending limit for today. Please come back tomorrow."
TOTAL_CAP_REACHED = "The demo has reached its spending limit and is paused."

_SESSION_ID = re.compile(SESSION_WORKSPACE_PATTERN)

# A test seam: called while a lock is held (the ledger's, or a session's row), after the counts
# are read and before anything is written. Tests use it to make two requests meet there.
_pause_while_locked: Callable[[], None] | None = None


class SessionInvalid(Exception):
    """The token is missing, tampered with, expired, or its session is gone. Plain words."""


class LimitReached(Exception):
    """A quota, a rate limit or a spend cap refuses the request. Plain words; nothing spent."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def money(value: Decimal) -> Decimal:
    """Round up to the ledger's six decimals, so a worst case is never under-counted."""
    return value.quantize(Decimal("0.000001"), rounding="ROUND_CEILING")


def embedding_worst_case(tokens: int) -> Decimal:
    return money(tokens * EMBEDDING_USD_PER_TOKEN)


def answer_worst_case(prompt_tokens: int, model: str = ANSWER_MODEL) -> Decimal:
    """The prompt's tokens at the model's input price, plus the most output it may write."""
    input_price, output_price = answer_prices(model)
    return money(prompt_tokens * input_price + MAX_ANSWER_OUTPUT_TOKENS * output_price)


def answer_cost(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    input_price, output_price = answer_prices(model)
    return money(input_tokens * input_price + output_tokens * output_price)


def answer_prices(model: str) -> tuple[Decimal, Decimal]:
    """Dollars per token (input, output). A model with no known price cannot be capped, so it is
    refused."""
    if model == ANSWER_MODEL:
        return ANSWER_INPUT_USD_PER_TOKEN, ANSWER_OUTPUT_USD_PER_TOKEN
    prices = PRICES_PER_MILLION.get(model)
    if prices is None:
        raise MissingSettingError(
            f"The answer model {model} has no known price, so it cannot be capped."
        )
    return Decimal(str(prices[0])) / 1_000_000, Decimal(str(prices[1])) / 1_000_000


def prompt_tokens(encoder: Encoder, *parts: str) -> int:
    """The tokens of a prompt, counted before it is sent, with a margin: counted with the
    embedding model's tokenizer (on this machine), 10% more, plus 64 for the messages' framing."""
    counted = sum(len(encoder.encode(part)) for part in parts)
    return math.ceil(counted * 1.1) + 64


# --- the secret and the token ------------------------------------------------------------------


def session_secret(settings: Settings) -> bytes:
    """SESSION_SECRET as bytes, or a plain error. The error never holds the secret."""
    value = settings.session_secret.get_secret_value() if settings.session_secret else ""
    if len(value) < MIN_SECRET_LENGTH:
        raise MissingSettingError(
            f"SESSION_SECRET must be set in .env, at least {MIN_SECRET_LENGTH} characters long."
        )
    return value.encode("utf-8")


def _signature(secret: bytes, payload: str) -> str:
    digest = hmac.new(secret, payload.encode("ascii"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def make_token(secret: bytes, workspace: str, expires_at: datetime) -> str:
    payload = f"{workspace}.{int(expires_at.timestamp())}"
    return f"{payload}.{_signature(secret, payload)}"


def read_token(secret: bytes, token: str | None, now: datetime) -> str:
    """The workspace a token names, if its signature holds and it has not expired."""
    if not token:
        raise SessionInvalid(NO_SESSION)
    parts = token.split(".")
    if len(parts) != 3 or not parts[1].isdigit():
        raise SessionInvalid(SESSION_ENDED)
    workspace, expires, signature = parts
    if not hmac.compare_digest(_signature(secret, f"{workspace}.{expires}"), signature):
        raise SessionInvalid(SESSION_ENDED)
    if not _SESSION_ID.fullmatch(workspace) or int(expires) <= now.timestamp():
        raise SessionInvalid(SESSION_ENDED)
    return workspace


def address_hash(secret: bytes, address: str) -> str:
    """A keyed hash of a network address: the address itself is never stored."""
    return hmac.new(secret, b"address:" + address.encode("utf-8"), hashlib.sha256).hexdigest()


# --- sessions --------------------------------------------------------------------------------


@dataclass(frozen=True)
class NewSession:
    workspace: str
    token: str
    expires_at: datetime


def create_session(
    factory: sessionmaker[Session], secret: bytes, address: str, now: datetime
) -> NewSession:
    """Start a session, unless this address already started 5 in the past hour."""
    hashed = address_hash(secret, address)
    with factory() as session, session.begin():
        # One address at a time, so two requests at once cannot both pass the limit.
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:h, 0))"), {"h": hashed}
        )
        recent = session.scalar(
            select(func.count())
            .select_from(WebSession)
            .where(WebSession.address_hash == hashed, WebSession.created_at > now - ADDRESS_WINDOW)
        )
        if recent >= MAX_SESSIONS_PER_ADDRESS:
            raise LimitReached(
                "Too many new sessions from your network in the past hour. Please try again later."
            )
        workspace = "web-" + secrets.token_hex(16)
        expires_at = now + SESSION_LIFETIME
        session.add(
            WebSession(
                workspace_id=workspace,
                created_at=now,
                expires_at=expires_at,
                address_hash=hashed,
            )
        )
    return NewSession(workspace, make_token(secret, workspace, expires_at), expires_at)


def check_session(
    factory: sessionmaker[Session], secret: bytes, token: str | None, now: datetime
) -> str:
    """The workspace of a valid token whose session still exists and has not expired."""
    workspace = read_token(secret, token, now)
    with factory() as session:
        expires_at = session.scalar(
            select(WebSession.expires_at).where(WebSession.workspace_id == workspace)
        )
    if expires_at is None or expires_at <= now:
        raise SessionInvalid(SESSION_ENDED)
    return workspace


def _locked_session(session: Session, workspace: str, now: datetime | None = None) -> WebSession:
    """The session's row, locked until the transaction ends. Given ``now``, a session that has
    ended by then (expired, or asked to be deleted) is refused too: a request that passed the
    token check just before a delete cannot slip in after it."""
    row = session.scalar(
        select(WebSession).where(WebSession.workspace_id == workspace).with_for_update()
    )
    if row is None or (now is not None and row.expires_at <= now):
        raise SessionInvalid(SESSION_ENDED)
    return row


# --- quotas ----------------------------------------------------------------------------------


def start_upload(
    factory: sessionmaker[Session], workspace: str, file_name: str, now: datetime | None = None
) -> int:
    """Count one file against the session and create its job, or refuse. A refused upload
    creates no job; an accepted one counts even if its job later fails. Given ``now``, a session
    that has ended by then is refused."""
    with factory() as session, session.begin():
        row = _locked_session(session, workspace, now)
        running = session.scalar(
            select(func.count())
            .select_from(IngestJob)
            .where(IngestJob.workspace_id == workspace, IngestJob.status.in_(("queued", "running")))
        )
        if _pause_while_locked is not None:
            _pause_while_locked()
        if running:
            raise LimitReached("Another file is still being processed. Please wait for it.")
        if row.files_used >= MAX_FILES:
            raise LimitReached(f"This session has used its {MAX_FILES} files.")
        row.files_used += 1
        job = IngestJob(workspace_id=workspace, file_name=file_name)
        session.add(job)
        session.flush()
        return job.id


def claim_content(
    factory: sessionmaker[Session], workspace: str, pdf_pages: int, tokens: int
) -> None:
    """Count a file's PDF pages and tokens against the session, or refuse. Called before
    anything is embedded; ``release_content`` gives them back if the file is not stored."""
    with factory() as session, session.begin():
        row = _locked_session(session, workspace)
        if row.pdf_pages_used + pdf_pages > MAX_SESSION_PDF_PAGES:
            left = MAX_SESSION_PDF_PAGES - row.pdf_pages_used
            raise LimitReached(
                f"This file would take the session past its {MAX_SESSION_PDF_PAGES} PDF pages "
                f"({left} left)."
            )
        if row.tokens_used + tokens > MAX_SESSION_TOKENS:
            left = MAX_SESSION_TOKENS - row.tokens_used
            raise LimitReached(
                f"This file would take the session past its {MAX_SESSION_TOKENS:,} tokens of "
                f"text ({left:,} left)."
            )
        row.pdf_pages_used += pdf_pages
        row.tokens_used += tokens


def release_content(
    factory: sessionmaker[Session], workspace: str, pdf_pages: int, tokens: int
) -> None:
    with factory() as session, session.begin():
        row = _locked_session(session, workspace)
        row.pdf_pages_used = max(0, row.pdf_pages_used - pdf_pages)
        row.tokens_used = max(0, row.tokens_used - tokens)


def start_question(factory: sessionmaker[Session], workspace: str, now: datetime) -> None:
    """Count one question against the session, or refuse (ended, too many, or too soon)."""
    with factory() as session, session.begin():
        row = _locked_session(session, workspace, now)
        if row.questions_used >= MAX_QUESTIONS:
            raise LimitReached(f"This session has used its {MAX_QUESTIONS} questions.")
        if row.last_question_at is not None and now - row.last_question_at < QUESTION_INTERVAL:
            raise LimitReached("Please wait a few seconds between questions.")
        row.questions_used += 1
        row.last_question_at = now


# --- the global caps -------------------------------------------------------------------------


@dataclass(frozen=True)
class Totals:
    today: Decimal  # settled today, plus every open reservation
    total: Decimal  # settled since the last reset, plus every open reservation


def _totals(session: Session, now: datetime) -> Totals:
    day_start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    last_reset = session.scalar(
        select(func.max(WebSpend.created_at)).where(WebSpend.kind == "total_reset")
    )
    paid = WebSpend.kind != "total_reset"
    open_ = session.scalar(
        select(func.coalesce(func.sum(WebSpend.reserved_usd), 0)).where(
            paid, WebSpend.spent_usd.is_(None)
        )
    )
    settled_today = session.scalar(
        select(func.coalesce(func.sum(WebSpend.spent_usd), 0)).where(
            paid, WebSpend.spent_usd.is_not(None), WebSpend.created_at >= day_start
        )
    )
    since_reset = select(func.coalesce(func.sum(WebSpend.spent_usd), 0)).where(
        paid, WebSpend.spent_usd.is_not(None)
    )
    if last_reset is not None:
        since_reset = since_reset.where(WebSpend.created_at > last_reset)
    settled_total = session.scalar(since_reset)
    return Totals(
        today=Decimal(settled_today) + Decimal(open_),
        total=Decimal(settled_total) + Decimal(open_),
    )


def _lock_ledger(session: Session) -> None:
    """One reservation at a time: this lock conflicts with itself, so a second transaction
    waits here until the first has written its reservation and committed."""
    session.execute(text("LOCK TABLE web_spend IN SHARE ROW EXCLUSIVE MODE"))


def reserve(
    factory: sessionmaker[Session],
    workspace: str | None,
    kind: str,
    worst_case: Decimal,
    now: datetime,
) -> int:
    """Reserve a call's worst case against both caps, or refuse before the call is made."""
    worst_case = money(Decimal(worst_case))
    with factory() as session, session.begin():
        _lock_ledger(session)
        totals = _totals(session, now)
        if _pause_while_locked is not None:
            _pause_while_locked()
        if totals.total + worst_case > TOTAL_CAP_USD:
            raise LimitReached(TOTAL_CAP_REACHED)
        if totals.today + worst_case > DAILY_CAP_USD:
            raise LimitReached(DAILY_CAP_REACHED)
        row = WebSpend(workspace_id=workspace, kind=kind, reserved_usd=worst_case, created_at=now)
        session.add(row)
        session.flush()
        return row.id


def settle(factory: sessionmaker[Session], reservation: int, cost: Decimal, now: datetime) -> None:
    """Replace a reservation by the cost the reply reports."""
    with factory() as session, session.begin():
        session.execute(
            update(WebSpend)
            .where(WebSpend.id == reservation, WebSpend.spent_usd.is_(None))
            .values(spent_usd=money(Decimal(cost)), settled_at=now)
        )


def keep_as_spent(factory: sessionmaker[Session], reservation: int, now: datetime) -> None:
    """A failed or timed-out call may still have been billed: its worst case counts as spent."""
    with factory() as session, session.begin():
        session.execute(
            update(WebSpend)
            .where(WebSpend.id == reservation, WebSpend.spent_usd.is_(None))
            .values(spent_usd=WebSpend.reserved_usd, settled_at=now)
        )


def settle_open_reservations(
    factory: sessionmaker[Session], now: datetime, older_than: timedelta | None = None
) -> int:
    """Settle open reservations as spent: all of them (at start-up), or those older than
    ``older_than`` (in the sweep). Over-counting after a crash is preferred to a reservation
    that holds part of a cap for ever. Returns how many were settled."""
    condition = [WebSpend.spent_usd.is_(None)]
    if older_than is not None:
        condition.append(WebSpend.created_at < now - older_than)
    with factory() as session, session.begin():
        return session.execute(
            update(WebSpend)
            .where(*condition)
            .values(spent_usd=WebSpend.reserved_usd, settled_at=now)
        ).rowcount


def reset_total(factory: sessionmaker[Session], now: datetime) -> Decimal:
    """Start counting the total cap afresh. The reset is a row of its own, with its time; the
    spend before it stays in the ledger. Returns the total counted before the reset."""
    with factory() as session, session.begin():
        _lock_ledger(session)
        before = _totals(session, now).total
        session.add(
            WebSpend(
                kind="total_reset",
                reserved_usd=Decimal(0),
                spent_usd=Decimal(0),
                created_at=now,
                settled_at=now,
            )
        )
    return before


# --- the capped model and embedder ---------------------------------------------------------------


class CappedLLM:
    """The answer model with both caps around each call: the worst case is reserved first (a
    refusal means the call is never made), then replaced by the cost the reply reports, or kept
    as spent if the call fails or times out. Nothing is retried here."""

    def __init__(self, llm, factory: sessionmaker[Session], workspace: str, encoder: Encoder):
        self.model = llm.model
        self._llm, self._factory, self._workspace, self._encoder = llm, factory, workspace, encoder

    def generate_json(self, system: str, user: str, schema: dict, name: str) -> LLMResult:
        tokens = prompt_tokens(self._encoder, system, user, json.dumps(schema), name)
        reservation = reserve(
            self._factory,
            self._workspace,
            "answer",
            answer_worst_case(tokens, self.model),
            utc_now(),
        )
        try:
            result = self._llm.generate_json(system, user, schema, name)
        except BaseException:
            keep_as_spent(self._factory, reservation, utc_now())
            raise
        if result.input_tokens <= 0:  # no usage reported: the worst case stays as spent
            keep_as_spent(self._factory, reservation, utc_now())
        else:
            cost = answer_cost(self.model, result.input_tokens, result.output_tokens)
            settle(self._factory, reservation, cost, utc_now())
        return result


class CappedEmbedder:
    """The embedder, for a question, with both caps around each request, as ``CappedLLM``."""

    def __init__(self, embedder, factory: sessionmaker[Session], workspace: str, encoder: Encoder):
        self.model = embedder.model
        self._embedder, self._factory = embedder, factory
        self._workspace, self._encoder = workspace, encoder

    def embed_batch(self, texts) -> EmbeddingResult:
        tokens = sum(len(self._encoder.encode(t)) for t in texts)
        reservation = reserve(
            self._factory, self._workspace, "embedding", embedding_worst_case(tokens), utc_now()
        )
        try:
            result = self._embedder.embed_batch(texts)
        except BaseException:
            keep_as_spent(self._factory, reservation, utc_now())
            raise
        settle(self._factory, reservation, embedding_worst_case(result.billed_tokens), utc_now())
        return result


# --- deleting a workspace, and the sweep -------------------------------------------------------


class WorkspaceBusy(Exception):
    """An upload is still being processed in this workspace. Plain words."""


BUSY = "A file is still being processed in this session."
DELETE_PENDING = (
    "A file is still being processed. Your session has ended now, and your files will be "
    "removed once that upload finishes: at most ten minutes after it."
)


def _own_session_only(workspace: str) -> None:
    if workspace == SAMPLE_WORKSPACE or not _SESSION_ID.fullmatch(workspace or ""):
        raise ValueError("only a session's own workspace can be deleted")


def _busy(session: Session, workspace: str) -> bool:
    return bool(
        session.scalar(
            select(func.count())
            .select_from(IngestJob)
            .where(IngestJob.workspace_id == workspace, IngestJob.status.in_(("queued", "running")))
        )
    )


def _delete_rows(session: Session, workspace: str) -> None:
    """Documents, chunks and cache rows (as rag_app, bound to the workspace), then the job and
    session rows. Inside the caller's transaction, with the session's row already locked."""
    if _pause_while_locked is not None:
        _pause_while_locked()
    scope_to_workspace(session, workspace)
    for model in (Chunk, Document, EmbeddingCacheEntry):
        session.execute(delete(model).where(model.workspace_id == workspace))
    session.execute(text("SET LOCAL ROLE NONE"))  # back to the login, for its own tables
    session.execute(delete(IngestJob).where(IngestJob.workspace_id == workspace))
    session.execute(delete(WebSession).where(WebSession.workspace_id == workspace))


def delete_workspace(factory: sessionmaker[Session], workspace: str) -> bool:
    """The sweep's delete: a session's documents, chunks and cache rows, then its job and
    session rows, in one transaction with the session's row locked, so nothing can be added
    while it runs.

    Refuses anything but a session's own workspace: never the sample, never another kind.
    Refuses while an upload is queued or running, since its job would store the file after
    the delete; the next sweep tries again. Deleting a session that is already gone does
    nothing. Returns True if a session was deleted. The spend ledger is not touched."""
    _own_session_only(workspace)
    with factory() as session, session.begin():
        row = session.scalar(
            select(WebSession).where(WebSession.workspace_id == workspace).with_for_update()
        )
        if row is None:
            return False
        if _busy(session, workspace):
            raise WorkspaceBusy(BUSY)
        _delete_rows(session, workspace)
    return True


def delete_session(factory: sessionmaker[Session], workspace: str, now: datetime) -> bool:
    """The visitor's delete. With no upload in progress, the session is deleted at once, as the
    sweep deletes it, and True is returned. With an upload in progress, the session is recorded
    as asked to be deleted by ending it now (its end time is set to ``now``): its token stops
    working at once, so it accepts no upload, question or second delete, and the sweep deletes
    it on its first round after the job has finished. False is returned then.

    The upload already running is left to finish, so its rows are stored and then deleted with
    the rest; none is left without its session."""
    _own_session_only(workspace)
    with factory() as session, session.begin():
        row = _locked_session(session, workspace, now)
        if not _busy(session, workspace):
            _delete_rows(session, workspace)
            return True
        row.expires_at = min(row.expires_at, now)
    return False


@dataclass(frozen=True)
class SweepResult:
    reservations_settled: int
    addresses_forgotten: int
    sessions_deleted: int


def sweep(factory: sessionmaker[Session], now: datetime) -> SweepResult:
    settled = settle_open_reservations(factory, now, older_than=STALE_AFTER)
    with factory() as session, session.begin():
        forgotten = session.execute(
            update(WebSession)
            .where(
                WebSession.address_hash.is_not(None),
                WebSession.created_at <= now - ADDRESS_WINDOW,
            )
            .values(address_hash=None)
        ).rowcount
        expired = session.scalars(
            select(WebSession.workspace_id)
            .where(WebSession.expires_at <= now)
            .order_by(WebSession.expires_at)  # oldest first
        ).all()
    deleted = 0
    for workspace in expired:
        try:
            deleted += delete_workspace(factory, workspace)
        except WorkspaceBusy:
            continue  # an upload is still running: the next sweep deletes it
        except Exception as exc:  # noqa: BLE001 - one failure must not stop the others
            log.error("sweep: a workspace could not be deleted (%s)", type(exc).__name__)
    return SweepResult(settled, forgotten, deleted)


INTERRUPTED = "The server restarted while the file was being processed. You can upload it again."


def on_start(factory: sessionmaker[Session], now: datetime) -> SweepResult:
    """At start-up nothing can be in flight: every open reservation is settled as spent, and
    every job still queued or running is marked failed, so it no longer holds the session's one
    upload slot. Then the sweep runs."""
    settle_open_reservations(factory, now)
    with factory() as session, session.begin():
        session.execute(
            update(IngestJob)
            .where(IngestJob.status.in_(("queued", "running")))
            .values(status="failed", error=INTERRUPTED, finished_at=now)
        )
    return sweep(factory, now)


def spend_report(factory: sessionmaker[Session], now: datetime) -> Totals:
    with factory() as session:
        return _totals(session, now)


# --- the manual reset command ----------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """``uv run python -m src.api.sessions reset-total``: run by hand, as the database owner."""
    from src.common.db import make_engine, make_session_factory

    if (argv or []) != ["reset-total"]:
        print("Usage: python -m src.api.sessions reset-total")
        return 2
    try:
        factory = make_session_factory(make_engine())
        before = reset_total(factory, utc_now())
    except MissingSettingError as exc:
        print(exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - report only the type, never the message
        print(f"Could not reset the total: {type(exc).__name__}")
        return 1
    print(f"The total spend is reset. ${before:.6f} counted before the reset stays in the ledger.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
