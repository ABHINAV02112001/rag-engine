"""The web app's API. Run it with ``uv run uvicorn src.api.app:app --host 127.0.0.1``.

Endpoints so far:

- ``POST /sessions``: start an anonymous session (at most 5 an hour from one network address).
  Answers with a signed token; every other request carries it in the ``X-Session-Token``
  header. The workspace a request belongs to comes only from that token, never from the request.
- ``POST /uploads``: save one file and start its upload job (src/api/jobs.py) in the
  background. Answers at once with the job's id.
- ``GET /jobs/{job_id}``: the job's status and progress in pages, and the plain reason if it
  failed. A session sees only its own jobs.

Every database statement runs under the web app's own login (APP_DATABASE_URL, role rag_web),
never as the database owner. Sessions, quotas, the global spend caps and the retention sweep
are in src/api/sessions.py; the sweep runs at start-up and every 10 minutes.

No error reaches the visitor as a stack trace or an internal message: refusals carry the plain
reason from the job's rules, and anything unexpected is answered with one fixed sentence and
logged by its type only. Nothing here logs a file name, file text or a question.
"""

import asyncio
import contextlib
import logging
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.api import sessions
from src.api.jobs import MAX_UPLOAD_BYTES, UploadRefused, run_job, save_upload
from src.api.sessions import LimitReached, SessionInvalid
from src.common.config import MissingSettingError, get_settings
from src.common.db import make_engine, make_session_factory, web_database_url
from src.common.models import IngestJob
from src.ingestion.embedder import Embedder, OpenAIEmbedder

log = logging.getLogger(__name__)

UPLOAD_FOLDER = Path(tempfile.gettempdir()) / "rag-web-uploads"
# Some room above the file limit for the form's own bytes.
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
SERVER_ERROR = "Something went wrong on the server. Please try again later."
TOO_LARGE = f"The file is too large. The limit is {MAX_UPLOAD_BYTES // 2**20} MB."


@dataclass
class WebState:
    session_factory: sessionmaker[Session]
    embedder: Embedder
    upload_folder: Path
    secret: bytes  # signs session tokens and hashes addresses; from SESSION_SECRET


@lru_cache
def web_state() -> WebState:
    """The web app's database login, embedder and upload folder, built once."""
    settings = get_settings()
    if settings.openai_api_key is None:
        raise MissingSettingError("OPENAI_API_KEY is not set.")
    return WebState(
        session_factory=make_session_factory(make_engine(web_database_url(settings))),
        # No retries: a failed request is never sent (and paid for) again without the visitor.
        embedder=OpenAIEmbedder(settings.openai_api_key, max_retries=0),
        upload_folder=UPLOAD_FOLDER,
        secret=sessions.session_secret(settings),
    )


def current_time() -> datetime:
    """The time, in UTC. A dependency, so tests can use a fake clock."""
    return sessions.utc_now()


State = Annotated[WebState, Depends(web_state)]
Now = Annotated[datetime, Depends(current_time)]


def current_workspace(
    state: State,
    now: Now,
    x_session_token: Annotated[str | None, Header()] = None,
) -> str:
    """The workspace of the request's session, from its signed token only."""
    try:
        return sessions.check_session(state.session_factory, state.secret, x_session_token, now)
    except SessionInvalid as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from None


Workspace = Annotated[str, Depends(current_workspace)]


async def sweep_every_ten_minutes(state: WebState) -> None:
    while True:
        await asyncio.sleep(sessions.SWEEP_EVERY.total_seconds())
        try:
            await asyncio.to_thread(sessions.sweep, state.session_factory, sessions.utc_now())
        except Exception as exc:  # noqa: BLE001 - logged by type only; the next sweep tries again
            log.error("sweep failed (%s)", type(exc).__name__)


@contextlib.asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """At start-up: settle every open reservation as spent, mark jobs a stopped process left
    unfinished as failed, and sweep. Then sweep every 10 minutes."""
    state = application.dependency_overrides.get(web_state, web_state)()
    now = application.dependency_overrides.get(current_time, current_time)()
    await asyncio.to_thread(sessions.on_start, state.session_factory, now)
    task = asyncio.create_task(sweep_every_ten_minutes(state))
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(
    title="rag-engine", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
)


@app.exception_handler(LimitReached)
async def limit_reached(request: Request, exc: LimitReached) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("request failed (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": SERVER_ERROR})


@app.middleware("http")
async def refuse_oversized_requests(request: Request, call_next):
    """Refuse a request whose declared length is over the limit before its body is read. A
    request that declares no length is still cut off by ``save_upload`` at the file limit."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_REQUEST_BYTES:
        return JSONResponse(status_code=413, content={"detail": TOO_LARGE})
    return await call_next(request)


@app.post("/sessions", status_code=201)
def new_session(request: Request, state: State, now: Now) -> dict[str, object]:
    address = request.client.host if request.client else "unknown"
    started = sessions.create_session(state.session_factory, state.secret, address, now)
    return {"token": started.token, "expires_at": started.expires_at.isoformat()}


@app.post("/uploads", status_code=202)
def upload(
    file: UploadFile,
    background: BackgroundTasks,
    workspace: Workspace,
    state: State,
) -> dict[str, object]:
    try:
        saved = save_upload(file.file, file.filename, state.upload_folder)
    except UploadRefused as exc:
        too_large = "too large" in str(exc)
        raise HTTPException(status_code=413 if too_large else 400, detail=str(exc)) from None
    try:
        job_id = sessions.start_upload(state.session_factory, workspace, saved.name)
    except BaseException:
        saved.path.unlink(missing_ok=True)
        raise
    background.add_task(
        run_job,
        job_id,
        saved,
        workspace,
        session_factory=state.session_factory,
        embedder=state.embedder,
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def job_status(
    job_id: int,
    workspace: Workspace,
    state: State,
) -> dict[str, object]:
    with state.session_factory() as session:
        job = session.scalar(
            select(IngestJob).where(IngestJob.id == job_id, IngestJob.workspace_id == workspace)
        )
    if job is None:
        raise HTTPException(status_code=404, detail="No such upload in this session.")
    return {
        "job_id": job.id,
        "file_name": job.file_name,
        "status": job.status,
        "pages_done": job.pages_done,
        "pages_total": job.pages_total,
        "error": job.error,
    }
