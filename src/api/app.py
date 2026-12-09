"""The web app's API. Run it with ``uv run uvicorn src.api.app:app --host 127.0.0.1``.

Endpoints so far:

- ``POST /sessions``: start an anonymous session (at most 5 an hour from one network address:
  the visitor's, as the local UI reports it in ``X-Visitor-Address``, believed only from a
  loopback connection).
  Answers with a signed token; every other request carries it in the ``X-Session-Token``
  header. The workspace a request belongs to comes only from that token, never from the request.
- ``POST /uploads``: save one file and start its upload job (src/api/jobs.py) in the
  background. Answers at once with the job's id.
- ``GET /jobs/{job_id}``: the job's status and progress in pages, and the plain reason if it
  failed. A session sees only its own jobs.
- ``DELETE /session``: delete the session's own files and rows at once (the sweep's delete);
  while an upload is in progress, end the session at once and leave the delete to the sweep.
- ``POST /questions``: answer a question with the measured pipeline (``PIPELINE_SETTINGS``
  from src/ask.py, imported, not copied), from the session's own files or, if the question
  asks for it, from the sample document; never both. The answer, each claim, each passage and
  each file name come back as plain strings: no HTML or Markdown is built. A claim names its
  passage by number, and a passage is located by its own pages or section; the
  page the model wrote is never sent.

Every database statement runs under the web app's own login (APP_DATABASE_URL, role rag_web),
never as the database owner. Sessions, quotas, the global spend caps and the retention sweep
are in src/api/sessions.py; the sweep runs at start-up and every 10 minutes.

No error reaches the visitor as a stack trace or an internal message: refusals carry the plain
reason from the job's rules, and anything unexpected is answered with one fixed sentence and
logged by its type only. Nothing here logs a file name, file text or a question.
"""

import asyncio
import contextlib
import ipaddress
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
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.agent.graph import GraphPipeline
from src.api import sessions
from src.api.jobs import MAX_UPLOAD_BYTES, UploadRefused, run_job, save_upload
from src.api.sessions import LimitReached, SessionInvalid
from src.ask import PIPELINE_SETTINGS
from src.common.config import MissingSettingError, get_settings
from src.common.db import make_engine, make_session_factory, scope_to_workspace, web_database_url
from src.common.models import Chunk, IngestJob
from src.common.types import Answer
from src.generation.answer import format_pages
from src.generation.llm import LLMError, OpenAILLM, StructuredLLM
from src.generation.naive import Reply
from src.ingestion.chunking import TiktokenEncoder
from src.ingestion.embedder import Embedder, EmbeddingError, OpenAIEmbedder

log = logging.getLogger(__name__)

UPLOAD_FOLDER = Path(tempfile.gettempdir()) / "rag-web-uploads"
# Some room above the file limit for the form's own bytes.
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
SERVER_ERROR = "Something went wrong on the server. Please try again later."
TOO_LARGE = f"The file is too large. The limit is {MAX_UPLOAD_BYTES // 2**20} MB."
# Fixed in eval/ablation.md ("When the model fails or times out").
ASK_FAILED = (
    "The answer could not be produced this time. Nothing was retried. You can ask again; it "
    "counts as a new question."
)
MAX_QUESTION_CHARACTERS = 1000
NOTHING_STORED = "There are no files in this session yet. Upload one and wait for it to finish."


@dataclass
class WebState:
    session_factory: sessionmaker[Session]
    embedder: Embedder
    upload_folder: Path
    secret: bytes  # signs session tokens and hashes addresses; from SESSION_SECRET
    llm: StructuredLLM  # the answer model, made with no retries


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
        # No retries, and the client's own 120-second limit.
        llm=OpenAILLM(
            settings.openai_api_key,
            settings.answer_model,
            settings.answer_reasoning_effort,
            max_retries=0,
        ),
    )


@lru_cache
def token_counter() -> TiktokenEncoder:
    return TiktokenEncoder()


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


@app.exception_handler(SessionInvalid)
async def session_invalid(request: Request, exc: SessionInvalid) -> JSONResponse:
    """A session that ended between the token check and the quota check (a delete landed)."""
    return JSONResponse(status_code=401, content={"detail": str(exc)})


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


# The UI calls the API from the server, so the connection's address is the UI's, the same for
# every visitor. The UI passes the visitor's own address in this header. It is believed only
# from a loopback connection, where the UI runs; from any other connection it is ignored, so
# nobody reaching the API directly can forge it. A value that is not an IP address is ignored.
VISITOR_HEADER = "X-Visitor-Address"


def visitor_address(request: Request) -> str:
    """The address the new-session limit counts: the visitor's, as the local UI reports it, or
    else the connection's own."""
    peer = request.client.host if request.client else "unknown"
    reported = request.headers.get(VISITOR_HEADER, "").strip()
    if not reported or not _is_loopback(peer):
        return peer
    try:
        return str(ipaddress.ip_address(reported))
    except ValueError:
        return peer


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


@app.post("/sessions", status_code=201)
def new_session(request: Request, state: State, now: Now) -> dict[str, object]:
    address = visitor_address(request)
    started = sessions.create_session(state.session_factory, state.secret, address, now)
    return {"token": started.token, "expires_at": started.expires_at.isoformat()}


@app.post("/uploads", status_code=202)
def upload(
    file: UploadFile,
    background: BackgroundTasks,
    workspace: Workspace,
    state: State,
    now: Now,
) -> dict[str, object]:
    try:
        saved = save_upload(file.file, file.filename, state.upload_folder)
    except UploadRefused as exc:
        too_large = "too large" in str(exc)
        raise HTTPException(status_code=413 if too_large else 400, detail=str(exc)) from None
    try:
        job_id = sessions.start_upload(state.session_factory, workspace, saved.name, now)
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


# --- questions ------------------------------------------------------------------------------


# Where a question is answered from: the session's own files (the default), or the sample
# document. Never both, so a sample passage can never appear in an answer about the visitor's
# own file. No other workspace can be named; any other field in the request is ignored.
SOURCES = {"own", "sample"}
BAD_SOURCE = 'The source must be "own" (your files) or "sample" (the sample document).'
NO_SAMPLE = "The sample document is not available right now."


class Question(BaseModel):
    question: str
    source: str = "own"


def build_pipeline(
    state: WebState,
    workspace: str,
    encoder=None,
    session_factory=None,
    *,
    charged_to: str | None = None,
) -> GraphPipeline:
    """The measured pipeline, searching ``workspace``, with both caps around its model and
    embedding calls, charged in the ledger to ``charged_to`` (the asking session; by default
    the workspace itself). ``session_factory`` is the web app's login unless a check passes
    another."""
    factory = session_factory or state.session_factory
    encoder = encoder or token_counter()
    payer = charged_to or workspace
    return GraphPipeline(
        session_factory=factory,
        workspace_id=workspace,
        embedder=sessions.CappedEmbedder(state.embedder, state.session_factory, payer, encoder),
        llm=sessions.CappedLLM(state.llm, state.session_factory, payer, encoder),
        settings=PIPELINE_SETTINGS,
    )


def location(hit) -> str:
    """Where a passage sits in its file, from the passage itself: its pages for a PDF, its file
    name and rows for a CSV, the headings above it for the other formats, or nothing."""
    if hit.source_format == "pdf":
        return format_pages(hit.pages)
    if hit.source_format == "csv":
        return ", ".join(hit.section)
    return "section " + " > ".join(hit.section) if hit.section else ""


def answer_payload(answer: Answer, reply: Reply) -> dict[str, object]:
    """Plain strings only. A claim names the passage it cites by number, found by the passage's
    chunk id; the model's own page and source number are not sent."""
    numbers = {hit.chunk_id: hit.rank for hit in reply.hits}
    claims = [
        {
            "text": citation.claim,
            "passage": numbers.get(citation.chunk_id) if citation.valid else None,
        }
        for citation in answer.citations
    ]
    passages = [
        {
            "number": hit.rank,
            "file_name": hit.document,
            "location": location(hit),
            "text": hit.text,
        }
        for hit in reply.hits
    ]
    return {
        "answer": answer.text,
        "abstained": answer.abstained,
        "claims_unreadable": answer.parse_failed,
        "claims": claims,
        "passages": passages,
    }


def has_stored_chunks(state: WebState, workspace: str) -> bool:
    with state.session_factory() as session:
        scope_to_workspace(session, workspace)
        return bool(
            session.scalar(
                select(func.count())
                .select_from(Chunk)
                .where(
                    Chunk.workspace_id == workspace,
                    Chunk.embedding_model == PIPELINE_SETTINGS.embedding_model,
                )
            )
        )


@app.post("/questions")
def ask(body: Question, workspace: Workspace, state: State, now: Now) -> dict[str, object]:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="The question is empty.")
    if len(question) > MAX_QUESTION_CHARACTERS:
        raise HTTPException(
            status_code=400,
            detail=f"The question is too long. The limit is {MAX_QUESTION_CHARACTERS} characters.",
        )
    if body.source not in SOURCES:
        raise HTTPException(status_code=400, detail=BAD_SOURCE)
    searched = sessions.SAMPLE_WORKSPACE if body.source == "sample" else workspace
    if not has_stored_chunks(state, searched):
        detail = NO_SAMPLE if body.source == "sample" else NOTHING_STORED
        raise HTTPException(status_code=409, detail=detail)
    # Counted against the asking session, whatever the source: its 30, its rate, both caps.
    sessions.start_question(state.session_factory, workspace, now)  # 30, one every 3 seconds
    try:
        reply = build_pipeline(state, searched, charged_to=workspace).respond(question)
    except LimitReached:
        raise
    except (EmbeddingError, LLMError) as exc:
        log.error("question failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=502, detail=ASK_FAILED) from None
    return answer_payload(reply.answer, reply)


# --- deleting the session ------------------------------------------------------------------


@app.delete("/session")
def delete_session(workspace: Workspace, state: State, now: Now) -> JSONResponse:
    """Delete the session's own workspace and its rows at once, with the sweep's own delete
    (200). While an upload is in progress the session is ended at once and the sweep deletes it
    once the upload has finished (202, with a plain message). Either way the token stops
    working. The workspace comes from the token only, so no other workspace can be named; the
    spend ledger is kept."""
    if sessions.delete_session(state.session_factory, workspace, now):
        return JSONResponse(status_code=200, content={"deleted": True})
    return JSONResponse(
        status_code=202, content={"deleted": False, "detail": sessions.DELETE_PENDING}
    )
