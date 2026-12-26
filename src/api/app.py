"""The web app's API. Run it with ``uv run uvicorn src.api.app:app --host 127.0.0.1``.

Endpoints so far:

- ``GET /``: the React app's built page; its files at ``/assets/...`` and ``/favicon.svg``, and
  the licenses of its fonts and packages at ``/font-licenses.txt`` and ``/package-licenses.txt``.
- ``POST /sessions``: start an anonymous session (at most 5 an hour from one network address:
  the connection's own, or the one forwarded by a proxy named in FORWARDED_ALLOW_IPS).
  Answers with a signed token; every other request carries it in the ``X-Session-Token``
  header. The workspace a request belongs to comes only from that token, never from the request.
- ``POST /uploads``: save one file and start its upload job (src/api/jobs.py) in the
  background. Answers at once with the job's id.
- ``GET /uploads``: the session's own files, oldest first: those stored and those still being
  processed. A file that failed is not listed, since nothing of it is kept.
- ``GET /jobs/{job_id}``: the job's status and progress in pages, and the plain reason if it
  failed. A session sees only its own jobs.
- ``GET /session``: when the session ends, and the files and questions it has used, as counted
  for its quotas.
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
are in src/api/sessions.py; the sweep runs at start-up and every 10 minutes. A file left in the
upload folder by a stopped process is deleted at start-up.

No error reaches the visitor as a stack trace or an internal message: refusals carry the plain
reason from the job's rules, and anything unexpected is answered with one fixed sentence and
logged by its type only. Nothing here logs a file name, file text or a question.

Every response carries the security headers below, the content security policy among them.
No CORS header is ever sent: the page and the API share one address.
"""

import asyncio
import contextlib
import logging
import os
import re
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.agent.graph import GraphPipeline, Reply
from src.api import sessions
from src.api.jobs import (
    MAX_UPLOAD_BYTES,
    UploadRefused,
    delete_leftover_uploads,
    run_job,
    save_upload,
)
from src.api.sessions import LimitReached, SessionInvalid
from src.ask import PIPELINE_SETTINGS
from src.common.config import MissingSettingError, get_settings
from src.common.db import make_engine, make_session_factory, scope_to_workspace, web_database_url
from src.common.models import Chunk, IngestJob, WebSession
from src.common.types import Answer
from src.generation.answer import format_pages
from src.generation.llm import LLMError, OpenAILLM, StructuredLLM
from src.ingestion.chunking import TiktokenEncoder
from src.ingestion.embedder import Embedder, EmbeddingError, OpenAIEmbedder

log = logging.getLogger(__name__)

UPLOAD_FOLDER = Path(tempfile.gettempdir()) / "rag-web-uploads"
# Some room above the file limit for the form's own bytes.
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
SERVER_ERROR = "Something went wrong on the server. Please try again later."
TOO_LARGE = f"The file is too large. The limit is {MAX_UPLOAD_BYTES // 2**20} MB."
# Fixed in eval/notes/web-app.md ("When the model fails or times out").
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
        raise MissingSettingError(
            "OPENAI_API_KEY is not set. Put your OpenAI API key in .env: the app does not start "
            "without one."
        )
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
    """At start-up: delete the files a stopped process left behind, settle every open reservation
    as spent, mark its unfinished jobs as failed, and sweep. Then sweep every 10 minutes."""
    try:
        state = application.dependency_overrides.get(web_state, web_state)()
    except MissingSettingError as exc:
        application.state.missing_setting = str(exc)  # read by PlainStartUpError
        raise
    now = application.dependency_overrides.get(current_time, current_time)()
    await asyncio.to_thread(delete_leftover_uploads, state.upload_folder)
    await asyncio.to_thread(sessions.on_start, state.session_factory, now)
    task = asyncio.create_task(sweep_every_ten_minutes(state))
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


class PlainStartUpError:
    """When a missing setting stops the start-up, the server prints the setting's own plain
    sentence instead of a stack trace. Any other failure is passed on unchanged."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_plainly(message: Message) -> None:
            missing = getattr(scope["app"].state, "missing_setting", None)
            if message["type"] == "lifespan.startup.failed" and missing:
                message = {**message, "message": missing}
            await send(message)

        await self.app(scope, receive, send_plainly if scope["type"] == "lifespan" else send)


app = FastAPI(
    title="rag-engine", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
)
app.add_middleware(PlainStartUpError)


@app.exception_handler(LimitReached)
async def limit_reached(request: Request, exc: LimitReached) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": str(exc)})


@app.exception_handler(SessionInvalid)
async def session_invalid(request: Request, exc: SessionInvalid) -> JSONResponse:
    """A session that ended between the token check and the quota check (a delete landed)."""
    return JSONResponse(status_code=401, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> Response:
    log.error("request failed (%s)", type(exc).__name__)
    # This handler runs outside the middleware, so it adds the headers itself.
    return with_security_headers(JSONResponse(status_code=500, content={"detail": SERVER_ERROR}))


# Sent with every response, the page's and the API's alike. The policy lets the page load
# scripts, styles, fonts and images and make requests only from its own address, so even a
# future bug that drew an image or a link from elsewhere could not make the browser fetch it.
# Inline styles are allowed (styles only, never scripts): the dialog components set them while
# running. No Access-Control-Allow-Origin is ever sent: the page and the API share one
# address, so no other website can call the API from a visitor's browser.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
        "frame-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def with_security_headers(response: Response) -> Response:
    response.headers.update(SECURITY_HEADERS)
    return response


@app.middleware("http")
async def refuse_oversized_requests(request: Request, call_next):
    """Refuse a request whose declared length is over the limit before its body is read. A
    request that declares no length is still cut off by ``save_upload`` at the file limit."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_REQUEST_BYTES:
        return JSONResponse(status_code=413, content={"detail": TOO_LARGE})
    return await call_next(request)


# Added last, so it runs outermost and also covers replies the middleware above gives itself.
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    return with_security_headers(await call_next(request))


UNKNOWN_PROXY = (
    "This request came through a proxy the server has not been told about, so no session was "
    "started."
)


def proxy_is_configured() -> bool:
    """Whether FORWARDED_ALLOW_IPS names the proxies to believe. "Every address" names none."""
    names = [n.strip() for n in os.environ.get("FORWARDED_ALLOW_IPS", "").split(",")]
    return any(names) and not any(n == "*" or n.endswith("/0") for n in names)


def visitor_address(request: Request) -> str:
    """The address the new-session limit counts: the connection's own, or the one forwarded by a
    proxy named in FORWARDED_ALLOW_IPS.

    uvicorn reads that variable too, and replaces the connection's address by the forwarded one
    before the app sees the request. When the variable is not set it does so for any connection
    from this machine, and the real address is then lost. So without it a request that carries a
    forwarded address is refused a session: ignoring the header here would be too late."""
    if "x-forwarded-for" in request.headers and not proxy_is_configured():
        log.warning("session refused: forwarded address, but FORWARDED_ALLOW_IPS names no proxy")
        raise HTTPException(status_code=400, detail=UNKNOWN_PROXY)
    return request.client.host if request.client else "unknown"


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


def job_payload(job: IngestJob) -> dict[str, object]:
    return {
        "job_id": job.id,
        "file_name": job.file_name,
        "status": job.status,
        "pages_done": job.pages_done,
        "pages_total": job.pages_total,
        "error": job.error,
    }


@app.get("/uploads")
def uploaded_files(workspace: Workspace, state: State) -> dict[str, object]:
    """The session's own files, for a page opened again: stored, or still being processed."""
    with state.session_factory() as session:
        listed = session.scalars(
            select(IngestJob)
            .where(IngestJob.workspace_id == workspace, IngestJob.status != "failed")
            .order_by(IngestJob.id)
        ).all()
    return {"uploads": [job_payload(job) for job in listed]}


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
    return job_payload(job)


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
    name and rows for a CSV, the headings above it for the other formats, or nothing.

    Pages are counted from the start of the file, which often differs from the number printed
    on the page, so the label says "of the file". Only this label does: the model's prompt
    names pages as it did when it was measured (``format_source``)."""
    if hit.source_format == "pdf":
        return f"{format_pages(hit.pages)} of the file"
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


# --- the session's use of its quotas ---------------------------------------------------------


@app.get("/session")
def session_usage(workspace: Workspace, state: State) -> dict[str, object]:
    """What the page's meters show: the counts the quotas are checked against."""
    with state.session_factory() as session:
        row = session.get(WebSession, workspace)
    if row is None:  # deleted since the token was checked
        raise SessionInvalid(sessions.SESSION_ENDED)
    return {
        "expires_at": row.expires_at.astimezone(UTC).isoformat(),
        "files_used": row.files_used,
        "questions_used": row.questions_used,
    }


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


# --- the page -------------------------------------------------------------------------------

# The React app's built files (``npm run build`` in web/). Served from three fixed paths only,
# so no file can ever answer in place of an API path. If the page has not been built, the API
# still starts and answers; only these paths say so.
PAGE_FOLDER = Path(__file__).resolve().parents[2] / "web" / "dist"
PAGE_NOT_BUILT = "The page has not been built."
NOT_FOUND = "Not found."
# Set here rather than guessed from the system, which on Windows can get them wrong.
MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
ASSET_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def page_folder() -> Path:
    """Where the built page is. A dependency, so tests can point it elsewhere."""
    return PAGE_FOLDER


Page = Annotated[Path, Depends(page_folder)]


def page_file(folder: Path, name: str, cache: str) -> FileResponse:
    path = folder / name
    media_type = MEDIA_TYPES.get(path.suffix)
    if (
        not ASSET_NAME.fullmatch(name)
        or media_type is None
        or not path.is_file()
        or path.resolve().parent != folder.resolve()
    ):
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": cache})


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def page(folder: Page) -> FileResponse:
    if not (folder / "index.html").is_file():
        raise HTTPException(status_code=404, detail=PAGE_NOT_BUILT)
    return page_file(folder, "index.html", "no-cache")


@app.api_route("/favicon.svg", methods=["GET", "HEAD"], include_in_schema=False)
def favicon(folder: Page) -> FileResponse:
    return page_file(folder, "favicon.svg", "no-cache")


def license_file(folder: Path, name: str) -> FileResponse:
    """The notices that must go wherever the page goes. The only text files served: ``.txt`` is
    not in MEDIA_TYPES, so none in ``/assets`` can be."""
    path = folder / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return FileResponse(
        path, media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-cache"}
    )


@app.api_route("/font-licenses.txt", methods=["GET", "HEAD"], include_in_schema=False)
def font_licenses(folder: Page) -> FileResponse:
    return license_file(folder, "font-licenses.txt")


@app.api_route("/package-licenses.txt", methods=["GET", "HEAD"], include_in_schema=False)
def package_licenses(folder: Page) -> FileResponse:
    return license_file(folder, "package-licenses.txt")


@app.api_route("/assets/{name}", methods=["GET", "HEAD"], include_in_schema=False)
def asset(name: str, folder: Page) -> FileResponse:
    """A built script, style sheet or font. Their names carry a hash of their content, so a
    browser may keep them for a year."""
    return page_file(folder / "assets", name, "public, max-age=31536000, immutable")
