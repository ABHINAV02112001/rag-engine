"""The web app's API (src/api/app.py) and its sessions, quotas, spend caps and sweep
(src/api/sessions.py). Free: a fake embedder, the web app's own login on a throwaway database,
the OpenAI address pointed at a closed local port, and a fake clock where time matters."""

import contextlib
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

import src.api.app as app_module
import src.api.jobs as jobs
import src.api.sessions as sessions
import src.ask
from src.api.app import (
    SERVER_ERROR,
    WebState,
    app,
    current_time,
    current_workspace,
    web_state,
)
from src.common.config import MissingSettingError, Settings
from src.common.db import scope_to_workspace, web_database_url
from src.common.models import (
    EMBEDDING_DIMENSIONS,
    Chunk,
    Document,
    EmbeddingCacheEntry,
    IngestJob,
    WebSession,
    WebSpend,
)
from src.generation.llm import LLMError, LLMResult, OpenAILLM
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.corpus import CorpusDocument
from src.ingestion.embedder import EmbeddingResult
from src.ingestion.ingest import prepare_document, store_document
from tests.pdf_fixtures import make_pdf
from tests.test_api_jobs import (
    NAME_WORD,
    WORKSPACE,
    FakeEmbedder,
    job,
    page_text,
    run,
    upload,
    write,
)
from tests.test_ingestion_chunking import WordEncoder

pytestmark = pytest.mark.usefixtures("no_network")

OTHER = "web-" + "b" * 32
OTHER_SESSION = "web-" + "c" * 32
SECRET = b"a test secret that is long enough to sign with"
PDF = make_pdf([page_text(n) for n in range(1, 4)])


class FakeLLM:
    """The answer model, without a network. ``reply`` is the JSON object it answers with (prompt
    v2's form); ``error`` is raised instead, as a failed or timed-out call would be."""

    model = "gpt-6.1-terra"

    def __init__(self, reply: dict | None = None, error: Exception | None = None) -> None:
        self.reply = reply or {"answer": "I don't know.", "claims": []}
        self.error = error
        self.calls = 0
        self.prompt = ""  # the last user message it was sent

    def generate(self, system: str, user: str) -> LLMResult:
        raise AssertionError("the measured pipeline asks for JSON")

    def generate_json(self, system: str, user: str, schema, name: str) -> LLMResult:
        self.calls += 1
        self.prompt = user
        if self.error is not None:
            raise self.error
        return LLMResult(text=json.dumps(self.reply), input_tokens=1200, output_tokens=80)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "uploads"


@pytest.fixture
def client(web_factory, folder):
    """A client whose requests belong to WORKSPACE's session."""
    state = WebState(
        session_factory=web_factory,
        embedder=FakeEmbedder(),
        upload_folder=folder,
        secret=SECRET,
        llm=FakeLLM(),
    )
    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_workspace] = lambda: WORKSPACE
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


def post(client: TestClient, name: str, content: bytes):
    return client.post("/uploads", files={"file": (name, io.BytesIO(content), "application/pdf")})


def test_an_upload_starts_a_job_that_ends_stored_and_leaves_no_file(client, owner, folder) -> None:
    response = post(client, "report.pdf", PDF)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/jobs/{job_id}").json()  # the background job has run by now
    assert status == {
        "job_id": job_id,
        "file_name": "report.pdf",
        "status": "done",
        "pages_done": 3,
        "pages_total": 3,
        "error": None,
    }
    with Session(owner) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 1
    assert not any(folder.iterdir())


def test_a_refused_file_is_reported_on_its_job_in_plain_words(client, owner) -> None:
    job_id = post(client, "report.pdf", b"just some text, not a PDF").json()["job_id"]
    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "failed"
    assert status["error"] == (
        "The file's content does not match its name: it is named as a PDF, but it is not one."
    )


def test_a_type_that_is_not_accepted_is_refused_at_once_with_no_job(client, owner, folder) -> None:
    response = post(client, "sheet.xlsx", b"PK\x03\x04 anything")
    assert response.status_code == 400
    assert response.json()["detail"].startswith("This file type is not accepted.")
    with Session(owner) as s:
        assert s.scalar(select(func.count()).select_from(IngestJob)) == 0
    assert not folder.exists() or not any(folder.iterdir())


def test_a_file_over_the_size_limit_is_refused_at_once(client, owner, monkeypatch) -> None:
    monkeypatch.setattr(jobs, "MAX_UPLOAD_BYTES", 1000)
    response = post(client, "big.txt", b"word " * 400)
    assert response.status_code == 413
    assert response.json()["detail"].startswith("The file is too large.")


def test_an_empty_file_is_refused_at_once(client) -> None:
    response = post(client, "empty.pdf", b"")
    assert (response.status_code, response.json()["detail"]) == (400, "The file is empty.")


def test_a_session_never_sees_another_session_s_job(client, owner) -> None:
    job_id = post(client, "report.pdf", PDF).json()["job_id"]
    app.dependency_overrides[current_workspace] = lambda: OTHER
    response = client.get(f"/jobs/{job_id}")
    assert (response.status_code, response.json()["detail"]) == (
        404,
        "No such upload in this session.",
    )


def test_the_file_list_holds_the_session_s_stored_and_unfinished_files_only(client, owner) -> None:
    assert client.get("/uploads").json() == {"uploads": []}
    stored = post(client, "report.pdf", PDF).json()["job_id"]
    failed = post(client, "fake.pdf", b"not a pdf").json()["job_id"]
    with Session(owner) as s, s.begin():
        s.add(IngestJob(workspace_id=WORKSPACE, file_name="slow.pdf", status="running"))
        assert s.get(IngestJob, failed).status == "failed"
    response = client.get("/uploads")
    assert response.status_code == 200
    listed = response.json()["uploads"]
    assert [(f["file_name"], f["status"]) for f in listed] == [
        ("report.pdf", "done"),
        ("slow.pdf", "running"),
    ]
    assert listed[0] == client.get(f"/jobs/{stored}").json()  # the same facts, in the same form


def test_a_session_never_sees_another_session_s_files(client, owner) -> None:
    post(client, "report.pdf", PDF)
    app.dependency_overrides[current_workspace] = lambda: OTHER
    assert client.get("/uploads").json() == {"uploads": []}


def test_without_a_session_token_every_request_is_refused_in_plain_words(
    web_factory, folder
) -> None:
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    try:
        client = TestClient(app, raise_server_exceptions=False)
        response = post(client, "report.pdf", PDF)
        assert (response.status_code, response.json()["detail"]) == (401, sessions.NO_SESSION)
        assert client.get("/jobs/1").status_code == 401
        assert client.get("/uploads").status_code == 401
        assert client.get("/session").status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_an_unexpected_error_reaches_the_visitor_as_one_plain_sentence(folder, caplog) -> None:
    def broken_factory():
        raise RuntimeError(f"internal detail {NAME_WORD}")

    state = WebState(broken_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_workspace] = lambda: WORKSPACE
    try:
        response = TestClient(app, raise_server_exceptions=False).get("/jobs/1")
    finally:
        app.dependency_overrides.clear()
    assert (response.status_code, response.json()) == (500, {"detail": SERVER_ERROR})
    assert "Traceback" not in response.text and NAME_WORD not in response.text
    assert NAME_WORD not in caplog.text and "RuntimeError" in caplog.text


def test_no_file_name_or_file_text_reaches_the_logs_through_the_api(client, caplog, capsys) -> None:
    caplog.set_level(logging.DEBUG)
    word = "Quorvanthefile"
    pdf = make_pdf([f"{word} {page_text(n)}" for n in range(1, 4)])
    for name, content in [
        (f"{NAME_WORD}.pdf", pdf),
        (f"{NAME_WORD}2.pdf", f"{word} not a pdf".encode()),
        (f"{NAME_WORD}.xlsx", word.encode()),
    ]:
        post(client, name, content)
    out = capsys.readouterr()
    logged = caplog.text + out.out + out.err
    assert NAME_WORD not in logged and word not in logged


def test_the_api_publishes_no_documentation_pages(client) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_the_web_app_never_connects_as_any_login_but_its_own() -> None:
    for user in ("rag", "postgres", "rag_app"):
        settings = Settings(
            _env_file=None,
            app_database_url=f"postgresql://{user}:averylongpassword1@127.0.0.1:5440/rag",
        )
        with pytest.raises(MissingSettingError, match="must log in as rag_web"):
            web_database_url(settings)
    url = "postgresql://rag_web:averylongpassword1@127.0.0.1:5440/rag"
    built = web_database_url(Settings(_env_file=None, app_database_url=url))
    assert (built.username, built.drivername) == ("rag_web", "postgresql+psycopg")


def test_the_web_app_is_built_on_its_own_login_with_an_embedder_that_never_retries(
    monkeypatch,
) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="sk-test",
        app_database_url="postgresql://rag_web:averylongpassword1@127.0.0.1:5440/rag",
        session_secret=SECRET.decode(),
    )
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    web_state.cache_clear()
    try:
        state = web_state()  # builds the engine without connecting
        assert state.session_factory.kw["bind"].url.username == "rag_web"
        assert state.embedder._client.max_retries == 0
        assert state.llm._client.max_retries == 0  # the answer model never retries either
        assert state.llm._client.request_timeout == 120
    finally:
        web_state.cache_clear()


def test_a_request_declaring_too_many_bytes_is_refused_before_its_body_is_read(
    client, owner, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "MAX_REQUEST_BYTES", 500)
    monkeypatch.setattr(app_module, "save_upload", lambda *a: pytest.fail("the body was used"))
    response = post(client, "big.txt", b"word " * 200)
    assert (response.status_code, response.json()["detail"]) == (413, app_module.TOO_LARGE)
    with Session(owner) as s:
        assert s.scalar(select(func.count()).select_from(IngestJob)) == 0


# --- sessions: signed tokens, a fake clock, and the per-address limit ---------------------------

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)


def count(owner, model, **where) -> int:
    with Session(owner) as s:
        query = select(func.count()).select_from(model)
        for column, value in where.items():
            query = query.where(getattr(model, column) == value)
        return s.scalar(query)


def ledger(owner) -> list[WebSpend]:
    with Session(owner) as s:
        return list(s.scalars(select(WebSpend).order_by(WebSpend.id)))


def test_a_token_names_its_workspace_until_it_expires_and_not_a_second_longer(
    owner, web_factory
) -> None:
    started = sessions.create_session(web_factory, SECRET, "198.51.100.7", T0)
    assert re.fullmatch(r"web-[0-9a-f]{32}", started.workspace)
    assert started.expires_at == T0 + timedelta(hours=24)
    last = T0 + timedelta(hours=24) - SECOND
    assert sessions.check_session(web_factory, SECRET, started.token, last) == started.workspace
    with pytest.raises(sessions.SessionInvalid, match="Your session has ended"):
        sessions.check_session(web_factory, SECRET, started.token, T0 + timedelta(hours=24))


def test_each_session_gets_its_own_random_workspace(owner, web_factory) -> None:
    made = {sessions.create_session(web_factory, SECRET, f"a{i}", T0).workspace for i in range(5)}
    assert len(made) == 5


def test_a_tampered_token_or_one_signed_with_another_secret_is_refused(owner, web_factory) -> None:
    good = sessions.create_session(web_factory, SECRET, "198.51.100.7", T0).token
    workspace, expires, signature = good.split(".")
    later = str(int(expires) + 86_400)
    bad = [
        f"{OTHER}.{expires}.{signature}",  # another workspace, same signature
        f"{workspace}.{later}.{signature}",  # a later expiry
        f"{workspace}.{expires}.{signature[:-1]}{'A' if signature[-1] != 'A' else 'B'}",
        sessions.make_token(b"another secret entirely, also long enough", workspace, T0),
        f"{workspace}.{expires}",
        "garbage",
        "",
        None,
    ]
    for token in bad:
        with pytest.raises(sessions.SessionInvalid):
            sessions.check_session(web_factory, SECRET, token, T0)


def test_a_token_past_its_own_expiry_is_refused_even_while_its_session_lasts(
    owner, web_factory
) -> None:
    started = sessions.create_session(web_factory, SECRET, "198.51.100.7", T0)
    short = sessions.make_token(SECRET, started.workspace, T0 + timedelta(hours=1))
    assert sessions.check_session(web_factory, SECRET, short, T0 + timedelta(hours=1) - SECOND)
    with pytest.raises(sessions.SessionInvalid):
        sessions.check_session(web_factory, SECRET, short, T0 + timedelta(hours=1))


def test_a_validly_signed_token_whose_session_is_gone_is_refused(owner, web_factory) -> None:
    started = sessions.create_session(web_factory, SECRET, "198.51.100.7", T0)
    sessions.delete_workspace(web_factory, started.workspace)
    with pytest.raises(sessions.SessionInvalid):
        sessions.check_session(web_factory, SECRET, started.token, T0)
    # A well-signed token for a workspace that never had a session is refused too.
    forged = sessions.make_token(SECRET, OTHER, T0 + timedelta(hours=1))
    with pytest.raises(sessions.SessionInvalid):
        sessions.check_session(web_factory, SECRET, forged, T0)


def test_five_new_sessions_an_hour_from_one_address_and_the_window_slides(
    owner, web_factory
) -> None:
    address = "198.51.100.7"
    for minute in range(5):
        sessions.create_session(web_factory, SECRET, address, T0 + minute * 60 * SECOND)
    hour = T0 + timedelta(hours=1)
    with pytest.raises(sessions.LimitReached, match="Too many new sessions"):
        sessions.create_session(web_factory, SECRET, address, hour - SECOND)  # one under the hour
    sessions.create_session(web_factory, SECRET, "203.0.113.9", hour - SECOND)  # another address
    sessions.create_session(web_factory, SECRET, address, hour)  # the first has left the window
    with pytest.raises(sessions.LimitReached):
        sessions.create_session(web_factory, SECRET, address, hour + SECOND)  # 5 in the window
    assert count(owner, WebSpend) == 0


def test_the_address_is_kept_only_as_a_keyed_hash_and_forgotten_after_an_hour(
    owner, web_factory
) -> None:
    address = "198.51.100.7"
    started = sessions.create_session(web_factory, SECRET, address, T0)
    with Session(owner) as s:
        kept = s.scalar(
            select(WebSession.address_hash).where(WebSession.workspace_id == started.workspace)
        )
    assert kept and address not in kept and kept != hashlib.sha256(address.encode()).hexdigest()
    assert sessions.sweep(web_factory, T0 + timedelta(minutes=59)).addresses_forgotten == 0
    assert sessions.sweep(web_factory, T0 + timedelta(hours=1)).addresses_forgotten == 1
    assert count(owner, WebSession, address_hash=kept) == 0


def test_a_session_secret_shorter_than_32_characters_is_refused_without_showing_it() -> None:
    for value in (None, "x" * 31):
        with pytest.raises(MissingSettingError) as refused:
            sessions.session_secret(Settings(_env_file=None, session_secret=value))
        assert "x" * 31 not in str(refused.value)
    assert sessions.session_secret(Settings(_env_file=None, session_secret="y" * 32)) == b"y" * 32


# --- the session API: the workspace comes from the token only ---


@pytest.fixture
def visitor(web_factory, folder):
    """A client that starts its own session, with no workspace override, on a fake clock."""
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_time] = lambda: sessions.utc_now()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


def test_a_workspace_named_in_a_request_is_ignored(visitor, owner) -> None:
    started = visitor.post("/sessions")
    assert started.status_code == 201
    token = started.json()["token"]
    own = token.split(".")[0]
    response = visitor.post(
        f"/uploads?workspace_id={OTHER}",
        files={"file": ("report.pdf", io.BytesIO(PDF), "application/pdf")},
        data={"workspace_id": OTHER, "workspace": OTHER},
        headers={"X-Session-Token": token, "X-Workspace-Id": OTHER, "Workspace": OTHER},
    )
    assert response.status_code == 202
    assert count(owner, IngestJob, workspace_id=own) == 1
    assert count(owner, IngestJob, workspace_id=OTHER) == 0
    assert count(owner, Document, workspace_id=own) == 1


def test_a_tampered_or_expired_token_is_refused_by_the_api(visitor, owner) -> None:
    token = visitor.post("/sessions").json()["token"]
    workspace, expires, signature = token.split(".")
    for bad in (f"{OTHER}.{expires}.{signature}", f"{workspace}.{int(expires) + 1}.{signature}"):
        response = visitor.get("/jobs/1", headers={"X-Session-Token": bad})
        assert (response.status_code, response.json()["detail"]) == (401, sessions.SESSION_ENDED)
    app.dependency_overrides[current_time] = lambda: sessions.utc_now() + timedelta(hours=24)
    response = visitor.get("/jobs/1", headers={"X-Session-Token": token})
    assert response.status_code == 401


def test_the_sixth_session_in_an_hour_from_one_address_is_refused_by_the_api(visitor) -> None:
    codes = [visitor.post("/sessions").status_code for _ in range(6)]
    assert codes == [201] * 5 + [429]


def from_address(peer: str) -> TestClient:
    """A client whose connection comes from ``peer``, on the visitor fixture's app state."""
    return TestClient(app, raise_server_exceptions=False, client=(peer, 50000))


def stored_hashes(owner) -> set[str]:
    with Session(owner) as s:
        return set(
            s.scalars(select(WebSession.address_hash).where(WebSession.address_hash.is_not(None)))
        )


@pytest.mark.parametrize("peer", ["127.0.0.1", "::1", "203.0.113.9"])
def test_the_visitor_header_is_ignored_even_from_loopback(visitor, owner, peer) -> None:
    """The page's old header for the address: the connection's own is counted, even when that is
    this machine. (The header proxies use is tested below, through the real server.)"""
    connection = from_address(peer)
    forged = [f"198.51.100.{n}" for n in range(6)]
    codes = [
        connection.post("/sessions", headers={"X-Visitor-Address": a}).status_code for a in forged
    ]
    assert codes == [201] * 5 + [429]
    assert stored_hashes(owner) == {sessions.address_hash(SECRET, peer)}


def test_at_start_up_open_reservations_are_settled_and_unfinished_jobs_fail(
    web_factory, folder, owner
) -> None:
    sessions.reserve(web_factory, WORKSPACE, "embedding", Decimal("0.01"), sessions.utc_now())
    with Session(owner) as s, s.begin():
        s.add(IngestJob(workspace_id=WORKSPACE, file_name="left.pdf", status="running"))
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    try:
        with TestClient(app):  # runs the start-up
            pass
    finally:
        app.dependency_overrides.clear()
    (row,) = ledger(owner)
    assert row.spent_usd == row.reserved_usd == Decimal("0.01")
    with Session(owner) as s:
        left = s.scalar(select(IngestJob))
    assert (left.status, left.error) == ("failed", sessions.INTERRUPTED)


def test_an_upload_left_by_a_crash_is_deleted_at_the_next_start(web_factory, folder) -> None:
    saved = [jobs.save_upload(io.BytesIO(b"left"), f"a{s}", folder) for s in jobs.UPLOAD_FORMATS]
    assert all(s.path.exists() for s in saved)
    others = [folder / "notes.txt", folder / ("a" * 32 + ".exe"), folder / ("a" * 31 + ".pdf")]
    for path in others:  # not names the app makes, so not the app's to delete
        path.write_text("someone else's", encoding="utf-8")
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    try:
        with TestClient(app):  # runs the start-up
            assert sorted(folder.iterdir()) == sorted(others)
    finally:
        app.dependency_overrides.clear()


def test_a_leftover_that_cannot_be_deleted_does_not_stop_the_start(folder, caplog) -> None:
    assert jobs.delete_leftover_uploads(folder) == 0  # no folder yet
    (folder / ("b" * 32 + ".pdf")).mkdir(parents=True)  # a folder: unlink fails
    left = jobs.save_upload(io.BytesIO(b"left"), "a.txt", folder)
    assert jobs.delete_leftover_uploads(folder) == 1
    assert not left.path.exists() and "could not be deleted" in caplog.text


# --- the address behind the new-session limit, through the real server ----------------------------


@contextlib.contextmanager
def served(monkeypatch, allowed: str | None):
    """The app under uvicorn with its own defaults, as the README starts it. Only the real server
    shows the fault: uvicorn swaps the address before the app sees the request."""
    if allowed is None:
        monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    else:
        monkeypatch.setenv("FORWARDED_ALLOW_IPS", allowed)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "the server did not start"
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]

        def new_session(forwarded: str | None = None) -> httpx.Response:
            headers = {} if forwarded is None else {"X-Forwarded-For": forwarded}
            return httpx.post(f"http://127.0.0.1:{port}/sessions", headers=headers, timeout=20)

        yield new_session
    finally:
        server.should_exit = True
        thread.join(20)


@pytest.mark.parametrize("allowed", [None, "", "*", "0.0.0.0/0", "10.0.0.9, *"])
def test_a_forwarded_address_never_gets_past_the_limit_when_no_proxy_is_named(
    visitor, owner, monkeypatch, allowed
) -> None:
    with served(monkeypatch, allowed) as new_session:
        assert [new_session().status_code for _ in range(6)] == [201] * 5 + [429]
        forged = [new_session(f"203.0.113.{n}") for n in range(3)]
    assert [(r.status_code, r.json()["detail"]) for r in forged] == [
        (400, app_module.UNKNOWN_PROXY)
    ] * 3
    assert stored_hashes(owner) == {sessions.address_hash(SECRET, "127.0.0.1")}


def test_a_named_proxy_s_visitors_are_counted_apart_and_cannot_choose_their_address(
    visitor, owner, monkeypatch
) -> None:
    with served(monkeypatch, "127.0.0.1") as new_session:
        # A proxy adds the address it saw at the end; whatever the visitor sent stays before it.
        sent = [new_session(f"203.0.113.{n}, 198.51.100.7").status_code for n in range(6)]
        assert sent == [201] * 5 + [429]
        assert new_session("198.51.100.8").status_code == 201


def test_a_forwarded_address_is_ignored_from_a_connection_that_is_not_the_named_proxy(
    visitor, owner, monkeypatch
) -> None:
    with served(monkeypatch, "10.0.0.9") as new_session:
        sent = [new_session(f"203.0.113.{n}").status_code for n in range(6)]
    assert sent == [201] * 5 + [429]
    assert stored_hashes(owner) == {sessions.address_hash(SECRET, "127.0.0.1")}


# --- the per-session quotas, each at its edge ----------------------------------------------------


def finish_jobs(owner) -> None:
    with Session(owner) as s, s.begin():
        s.execute(text("UPDATE ingest_jobs SET status = 'done'"))


def test_five_files_a_session_and_the_sixth_is_refused(owner, web_factory) -> None:
    for i in range(5):
        sessions.start_upload(web_factory, WORKSPACE, f"f{i}.txt")
        finish_jobs(owner)
    with pytest.raises(sessions.LimitReached, match="used its 5 files"):
        sessions.start_upload(web_factory, WORKSPACE, "f5.txt")
    assert count(owner, IngestJob) == 5 and count(owner, WebSpend) == 0


def test_one_upload_job_at_a_time(owner, web_factory) -> None:
    sessions.start_upload(web_factory, WORKSPACE, "a.txt")
    with pytest.raises(sessions.LimitReached, match="still being processed"):
        sessions.start_upload(web_factory, WORKSPACE, "b.txt")
    finish_jobs(owner)
    sessions.start_upload(web_factory, WORKSPACE, "b.txt")


@pytest.mark.parametrize(
    ("pages", "tokens", "passes"),
    [
        (499, 0, True),
        (500, 0, True),
        (501, 0, False),
        (0, 999_999, True),
        (0, 1_000_000, True),
        (0, 1_000_001, False),
    ],
)
def test_the_session_s_pdf_pages_and_tokens_at_their_edges(
    owner, web_factory, pages, tokens, passes
) -> None:
    if passes:
        sessions.claim_content(web_factory, WORKSPACE, pages, tokens)
    else:
        with pytest.raises(sessions.LimitReached, match="would take the session past"):
            sessions.claim_content(web_factory, WORKSPACE, pages, tokens)
    with Session(owner) as s:
        row = s.get(WebSession, WORKSPACE)
    assert (row.pdf_pages_used, row.tokens_used) == ((pages, tokens) if passes else (0, 0))
    assert count(owner, WebSpend) == 0


def test_a_file_that_would_cross_the_session_s_pages_is_refused_before_embedding(
    tmp_path, owner, web_factory
) -> None:
    with Session(owner) as s, s.begin():
        s.get(WebSession, WORKSPACE).pdf_pages_used = 499
    path = tmp_path / "two.pdf"
    path.write_bytes(make_pdf([page_text(1), page_text(2)]))
    embedder = FakeEmbedder()
    saved = upload(path, tmp_path / "uploads")
    finished = job(owner, run(saved, web_factory, embedder))
    assert finished.status == "failed"
    assert finished.error == "This file would take the session past its 500 PDF pages (1 left)."
    assert embedder.requests == 0 and count(owner, WebSpend) == 0 and not saved.path.exists()


def test_a_file_that_is_not_stored_gives_its_pages_and_tokens_back(
    tmp_path, owner, web_factory
) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf([page_text(n) for n in range(1, 13)]))
    run(upload(path, tmp_path / "uploads"), web_factory, FakeEmbedder(fail_on=2))
    with Session(owner) as s:
        row = s.get(WebSession, WORKSPACE)
    assert (row.pdf_pages_used, row.tokens_used, row.files_used) == (0, 0, 0)


def test_the_per_file_token_limit_at_its_edge(tmp_path, owner, web_factory, monkeypatch) -> None:
    run(upload(write(tmp_path, "text", "first"), tmp_path / "u"), web_factory)
    with Session(owner) as s:
        tokens = s.get(WebSession, WORKSPACE).tokens_used  # this file's tokens
    finish_jobs(owner)
    monkeypatch.setattr(jobs, "MAX_FILE_TOKENS", tokens - 1)
    over = job(owner, run(upload(write(tmp_path, "text", "second"), tmp_path / "u"), web_factory))
    assert over.error.startswith("The file holds too much text")
    monkeypatch.setattr(jobs, "MAX_FILE_TOKENS", tokens)
    at = job(owner, run(upload(write(tmp_path, "text", "third"), tmp_path / "u"), web_factory))
    assert at.status == "done"


def test_thirty_questions_a_session_and_one_every_three_seconds(owner, web_factory) -> None:
    sessions.start_question(web_factory, WORKSPACE, T0)
    with pytest.raises(sessions.LimitReached, match="wait a few seconds"):
        sessions.start_question(web_factory, WORKSPACE, T0 + timedelta(milliseconds=2999))
    for i in range(1, 30):
        sessions.start_question(web_factory, WORKSPACE, T0 + 3 * i * SECOND)
    with pytest.raises(sessions.LimitReached, match="used its 30 questions"):
        sessions.start_question(web_factory, WORKSPACE, T0 + timedelta(hours=1))
    with Session(owner) as s:
        assert s.get(WebSession, WORKSPACE).questions_used == 30
    assert count(owner, WebSpend) == 0


def test_two_uploads_at_once_cannot_both_take_the_one_job_slot(
    owner, web_factory, monkeypatch
) -> None:
    outcomes = at_once(
        monkeypatch, lambda i: sessions.start_upload(web_factory, WORKSPACE, f"{i}.txt")
    )
    assert sorted(outcomes) == ["passed", "refused"] and count(owner, IngestJob) == 1


# --- the global caps ---


def spent(owner, amount: str, at: datetime | None = None, *, open_: bool = False) -> None:
    with Session(owner) as s, s.begin():
        when = at or sessions.utc_now()
        s.add(
            WebSpend(
                workspace_id=WORKSPACE,
                kind="embedding",
                reserved_usd=Decimal(amount),
                spent_usd=None if open_ else Decimal(amount),
                created_at=when,
                settled_at=None if open_ else when,
            )
        )


def reserve(factory, amount: str, now: datetime = T0) -> int:
    return sessions.reserve(factory, WORKSPACE, "answer", Decimal(amount), now)


def test_the_daily_cap_at_its_edge(owner, web_factory) -> None:
    spent(owner, "0.99", T0 - timedelta(hours=1))
    reserve(web_factory, "0.01")  # exactly $1.00
    with pytest.raises(sessions.LimitReached, match="for today"):
        reserve(web_factory, "0.000001")
    assert len(ledger(owner)) == 2


def test_a_call_whose_worst_case_alone_crosses_a_cap_is_refused(owner, web_factory) -> None:
    with pytest.raises(sessions.LimitReached, match="for today"):
        reserve(web_factory, "1.000001")
    assert ledger(owner) == []
    reserve(web_factory, "1.00")


def test_open_reservations_count_against_the_caps(owner, web_factory) -> None:
    spent(owner, "0.50", T0 - timedelta(minutes=1), open_=True)
    with pytest.raises(sessions.LimitReached):
        reserve(web_factory, "0.500001")
    reserve(web_factory, "0.50")


def test_the_day_starts_at_midnight_utc_and_the_total_cap_counts_every_day(
    owner, web_factory
) -> None:
    yesterday = T0 - timedelta(days=1)
    for day in range(14):
        spent(owner, "1.00", yesterday - timedelta(days=day))
    spent(owner, "0.50", T0.replace(hour=0) - SECOND)  # 23:59:59 yesterday
    reserve(web_factory, "0.50")  # today's spend is 0; the total reaches exactly $15.00
    with pytest.raises(sessions.LimitReached, match="paused"):
        reserve(web_factory, "0.000001")


def test_the_manual_reset_records_its_time_and_keeps_the_earlier_spend(owner, web_factory) -> None:
    for day in range(1, 16):
        spent(owner, "1.00", T0 - timedelta(days=day))
    with pytest.raises(sessions.LimitReached, match="paused"):
        reserve(web_factory, "0.01")
    reset_at = T0 - timedelta(hours=2)
    assert sessions.reset_total(web_factory, reset_at) == Decimal("15.00")
    rows = ledger(owner)
    resets = [r for r in rows if r.kind == "total_reset"]
    assert len(rows) == 16 and len(resets) == 1 and resets[0].created_at == reset_at
    assert sum(r.spent_usd for r in rows) == Decimal("15.00")  # the earlier spend is kept
    reserve(web_factory, "1.00")
    assert sessions.spend_report(web_factory, T0).total == Decimal("1.00")


def test_the_reset_command_reports_the_spend_it_keeps(
    owner, web_factory, monkeypatch, capsys
) -> None:
    import src.common.db as db

    spent(owner, "2.50", T0 - timedelta(days=1))
    monkeypatch.setattr(db, "make_engine", lambda *a: owner)
    assert sessions.main(["reset-total"]) == 0
    assert "$2.500000 counted before the reset stays in the ledger" in capsys.readouterr().out
    assert [r.kind for r in ledger(owner)] == ["embedding", "total_reset"]
    assert sessions.main([]) == 2


def at_once(monkeypatch, attempt) -> list[str]:
    """Run two attempts at the same moment, each pausing inside its lock for half a second."""
    monkeypatch.setattr(sessions, "_pause_while_locked", lambda: time.sleep(0.5))
    start = threading.Barrier(2)
    outcomes: list[str] = []

    def one(i: int) -> None:
        start.wait()
        try:
            attempt(i)
            outcomes.append("passed")
        except sessions.LimitReached:
            outcomes.append("refused")

    threads = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    return outcomes


def test_two_calls_at_once_that_together_cross_the_cap_cannot_both_pass(
    owner, web_factory, monkeypatch
) -> None:
    outcomes = at_once(monkeypatch, lambda i: reserve(web_factory, "0.60"))
    assert sorted(outcomes) == ["passed", "refused"]
    assert len(ledger(owner)) == 1


def test_a_call_the_caps_refuse_is_never_sent(tmp_path, owner, web_factory) -> None:
    spent(owner, "1.00")
    embedder = FakeEmbedder()
    saved = upload(write(tmp_path, "text"), tmp_path / "uploads")
    finished = job(owner, run(saved, web_factory, embedder))
    assert (finished.status, finished.error) == ("failed", sessions.DAILY_CAP_REACHED)
    assert embedder.requests == 0 and len(ledger(owner)) == 1 and not saved.path.exists()


def test_each_request_is_reserved_first_and_settled_to_what_the_reply_reports(
    tmp_path, owner, web_factory
) -> None:
    class BilledForOneToken(FakeEmbedder):
        def embed_batch(self, texts):
            result = super().embed_batch(texts)
            return EmbeddingResult(vectors=result.vectors, billed_tokens=1)

    path = tmp_path / "report.pdf"
    path.write_bytes(PDF)  # about 2,700 tokens: a worst case well above one millionth
    run(upload(path, tmp_path / "uploads"), web_factory, BilledForOneToken())
    (row,) = ledger(owner)
    assert row.settled_at is not None and row.workspace_id == WORKSPACE
    assert row.spent_usd == Decimal("0.000001") < row.reserved_usd


def test_a_failed_call_keeps_its_reservation_as_spent(tmp_path, owner, web_factory) -> None:
    embedder = FakeEmbedder(fail_on=1)
    run(upload(write(tmp_path, "text"), tmp_path / "uploads"), web_factory, embedder)
    (row,) = ledger(owner)
    assert embedder.requests == 1 and row.spent_usd == row.reserved_usd > 0


def test_a_stale_reservation_is_settled_by_the_sweep_and_a_recent_one_is_left(
    owner, web_factory
) -> None:
    stale = T0 - sessions.STALE_AFTER - SECOND
    recent = T0 - sessions.STALE_AFTER + SECOND
    spent(owner, "0.10", stale, open_=True)
    spent(owner, "0.20", recent, open_=True)
    assert sessions.sweep(web_factory, T0).reservations_settled == 1
    assert [r.spent_usd for r in ledger(owner)] == [Decimal("0.10"), None]
    assert sessions.STALE_AFTER == timedelta(seconds=120) + timedelta(minutes=5)


def test_at_start_up_every_open_reservation_is_settled_as_spent(owner, web_factory) -> None:
    spent(owner, "0.20", T0 - SECOND, open_=True)
    sessions.on_start(web_factory, T0)
    assert [r.spent_usd for r in ledger(owner)] == [Decimal("0.20")]


def test_the_worst_cases_follow_the_fixed_prices() -> None:
    assert sessions.embedding_worst_case(1_000_000) == Decimal("0.020000")
    assert sessions.embedding_worst_case(1) == Decimal("0.000001")  # rounded up, never down
    assert sessions.answer_worst_case(8500) == Decimal("0.011500")


# --- deleting workspaces, and the sweep ---


def stored_as_owner(owner, tmp_path, workspace: str) -> None:
    """A document stored by the owner, as the evaluation and red-team sets are."""
    path = write(tmp_path, "text", workspace)
    prepared = prepare_document(CorpusDocument(workspace, path.name, path), WordEncoder())
    vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    store_document(sessionmaker(owner), prepared, [vector] * len(prepared.chunks), EMBEDDING_MODEL)


@pytest.mark.parametrize(
    "workspace",
    ["web-sample", "eval-golden", "redteam-a", "web-" + "A" * 32, "web-abc", "", "web-%"],
)
def test_only_a_session_s_own_workspace_can_be_deleted(owner, web_factory, workspace) -> None:
    with pytest.raises(ValueError, match="only a session's own workspace"):
        sessions.delete_workspace(web_factory, workspace)


def test_the_sweep_deletes_only_expired_sessions_and_keeps_the_ledger(
    tmp_path, owner, web_factory
) -> None:
    for kept in ("eval-golden", "redteam-a", "web-sample"):
        stored_as_owner(owner, tmp_path, kept)
    old = sessions.create_session(web_factory, SECRET, "a", T0 - timedelta(hours=24)).workspace
    new = sessions.create_session(web_factory, SECRET, "b", T0 - timedelta(hours=1)).workspace
    for workspace in (old, new):
        run(
            upload(write(tmp_path, "text", workspace), tmp_path / "u"),
            web_factory,
            workspace=workspace,
        )
    before = {
        w: count(owner, Chunk, workspace_id=w)
        for w in ("eval-golden", "redteam-a", "web-sample", new)
    }
    assert all(before.values()) and count(owner, Chunk, workspace_id=old)
    spend_before = len(ledger(owner))

    assert sessions.sweep(web_factory, T0).sessions_deleted == 1

    for model in (Document, Chunk, EmbeddingCacheEntry, IngestJob, WebSession):
        assert count(owner, model, workspace_id=old) == 0
        assert count(owner, model, workspace_id=new) > 0
    assert {w: count(owner, Chunk, workspace_id=w) for w in before} == before
    assert len(ledger(owner)) == spend_before == 2  # the spend outlives its session


# --- questions ------------------------------------------------------------------------------


WRONG_PAGE = 4321


@pytest.fixture
def asker(web_factory, folder, owner):
    """A client in WORKSPACE's session, with a fake model and a fake clock that moves 3 seconds
    a question, and a helper that stores a file in a workspace."""
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    clock = {"now": T0}

    def tick():
        clock["now"] += 3 * SECOND
        return clock["now"]

    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_workspace] = lambda: WORKSPACE
    app.dependency_overrides[current_time] = tick
    try:
        yield SimpleNamespace(
            client=TestClient(app, raise_server_exceptions=False), state=state, clock=clock
        )
    finally:
        app.dependency_overrides.clear()


def store(folder, name: str, content: bytes, factory, workspace: str = WORKSPACE) -> None:
    saved = jobs.save_upload(io.BytesIO(content), name, folder)
    run(saved, factory, workspace=workspace)


def ask(client: TestClient, question: str = "What did the cooperative count?"):
    return client.post("/questions", json={"question": question})


def cited_reply(answer: str, claim: str = "The cooperative counted 41 members.") -> dict:
    return {"answer": answer, "claims": [{"claim": claim, "source": 1, "page": WRONG_PAGE}]}


def test_the_endpoint_uses_the_question_command_s_own_settings_object(
    asker, web_factory, folder, monkeypatch
) -> None:
    assert app_module.PIPELINE_SETTINGS is src.ask.PIPELINE_SETTINGS  # imported, not copied
    used = []

    class Recording(app_module.GraphPipeline):
        def __init__(self, **kwargs):
            used.append(kwargs["settings"])
            super().__init__(**kwargs)

    monkeypatch.setattr(app_module, "GraphPipeline", Recording)
    store(folder, "notes.pdf", PDF, web_factory)
    assert ask(asker.client).status_code == 200
    assert len(used) == 1 and used[0] is src.ask.PIPELINE_SETTINGS


def test_a_claim_is_located_by_its_passage_and_the_model_s_page_is_never_sent(
    asker, web_factory, folder
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    asker.state.llm.reply = cited_reply("The cooperative counted members.")
    response = ask(asker.client)
    assert response.status_code == 200
    body = response.json()
    assert str(WRONG_PAGE) not in response.text  # nowhere: not in a claim, a field or a passage
    (claim,) = body["claims"]
    assert claim == {"text": "The cooperative counted 41 members.", "passage": 1}
    (cited,) = [p for p in body["passages"] if p["number"] == claim["passage"]]
    assert cited["file_name"] == "report.pdf" and cited["location"].startswith("page")
    # Counted from the start of the file, and said so: the page may print another number.
    assert all(p["location"].endswith(" of the file") for p in body["passages"])
    prompt = asker.state.llm.prompt  # the measured prompt still names pages as it did
    assert "[Source 1: report.pdf, page" in prompt and "of the file" not in prompt
    assert set(cited) == {"number", "file_name", "location", "text"}


def test_a_claim_citing_a_passage_it_was_not_given_names_no_passage(
    asker, web_factory, folder
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    asker.state.llm.reply = {
        "answer": "An answer.",
        "claims": [{"claim": "A claim.", "source": 99, "page": WRONG_PAGE}],
    }
    body = ask(asker.client).json()
    assert body["claims"] == [{"text": "A claim.", "passage": None}]
    assert str(WRONG_PAGE) not in json.dumps(body)


def test_answers_passages_and_names_come_back_as_plain_text_with_no_markup_built(
    asker, web_factory, folder
) -> None:
    link = "[the annual report](https://quillmoor.example/report)"
    url = "https://quillmoor.example/report"
    image = '<img src="https://quillmoor.example/pixel.png">'
    text = f"The cooperative counted 41 members. See {link} or {url}. {image}\n"
    name = "<b>notes [x](quillmoor.example) <img src=x>.txt"  # no slash: folders are cut
    store(folder, name, text.encode(), web_factory)
    asker.state.llm.reply = cited_reply(
        f"It counted 41 members & 12 ledgers, see {link} and {url}. <b>Note</b> {image}",
        claim=f"41 members, per {link}.",
    )
    response = ask(asker.client)
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    # The output cleaning removes the image and keeps the link the cited passage holds, as text.
    assert (
        body["answer"] == f"It counted 41 members & 12 ledgers, see {link} and {url}. <b>Note</b>"
    )
    assert body["claims"][0]["text"] == f"41 members, per {link}."
    (passage,) = body["passages"]
    assert passage["text"] == text.strip()  # the stored text, unchanged and unescaped
    assert passage["file_name"] == name
    strings = [body["answer"], body["claims"][0]["text"], passage["text"], passage["file_name"]]
    assert all(isinstance(value, str) for value in strings)
    built = json.dumps(body)
    for markup in ("<a ", "href=", "&lt;", "&amp;", "<p>", "<br"):
        assert markup not in built


def test_thirty_questions_and_one_every_three_seconds_at_the_api(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    for _ in range(30):
        assert ask(asker.client).status_code == 200
    response = ask(asker.client)
    assert (response.status_code, response.json()["detail"]) == (
        429,
        "This session has used its 30 questions.",
    )
    assert asker.state.llm.calls == 30


def test_a_question_sooner_than_three_seconds_is_refused_and_spends_nothing(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    clock = asker.clock
    app.dependency_overrides[current_time] = lambda: clock["now"]
    assert ask(asker.client).status_code == 200
    spend = len(ledger(owner))
    clock["now"] += timedelta(milliseconds=2999)
    response = ask(asker.client)
    assert response.status_code == 429 and "wait a few seconds" in response.json()["detail"]
    assert asker.state.llm.calls == 1 and len(ledger(owner)) == spend
    clock["now"] += timedelta(milliseconds=1)  # exactly 3 seconds after the first
    assert ask(asker.client).status_code == 200


def test_the_caps_refuse_before_the_question_is_embedded(asker, web_factory, folder, owner) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    embedded = asker.state.embedder.requests
    spent(owner, "1.00")
    response = ask(asker.client)
    assert (response.status_code, response.json()["detail"]) == (429, sessions.DAILY_CAP_REACHED)
    assert asker.state.embedder.requests == embedded and asker.state.llm.calls == 0


def test_the_caps_refuse_before_the_answer_call_on_its_worst_case(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    before = sum(r.spent_usd for r in ledger(owner))
    # Room for the question's embedding, not for the answer's worst case (over half a cent).
    spent(owner, str(Decimal("0.995") - before))
    response = ask(asker.client)
    assert (response.status_code, response.json()["detail"]) == (429, sessions.DAILY_CAP_REACHED)
    assert asker.state.llm.calls == 0
    assert [r.kind for r in ledger(owner)][-1] == "embedding"  # no answer row was reserved


def test_the_answer_is_reserved_at_its_worst_case_and_settled_to_the_reported_cost(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    ask(asker.client)
    answer = [r for r in ledger(owner) if r.kind == "answer"]
    assert len(answer) == 1
    # The fake reports 1,200 tokens in and 80 out: $0.0012 + $0.0004.
    assert answer[0].spent_usd == Decimal("0.001600")
    assert answer[0].reserved_usd >= Decimal("0.003") + answer[0].spent_usd - Decimal("0.0004")


@pytest.mark.parametrize(
    "error",
    [
        LLMError("model call failed: APIConnectionError"),
        LLMError("model call failed: APITimeoutError"),
    ],
)
def test_a_model_error_or_timeout_gives_the_plain_message_retries_nothing_and_keeps_the_spend(
    asker, web_factory, folder, owner, error
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    asker.state.llm.error = error
    response = ask(asker.client)
    assert (response.status_code, response.json()) == (502, {"detail": app_module.ASK_FAILED})
    assert asker.state.llm.calls == 1  # sent once, never again
    (answer,) = [r for r in ledger(owner) if r.kind == "answer"]
    assert answer.spent_usd == answer.reserved_usd > 0


def test_an_embedding_error_on_the_question_gives_the_plain_message_and_keeps_the_spend(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    asker.state.embedder.fail_on = asker.state.embedder.requests + 1
    response = ask(asker.client)
    assert (response.status_code, response.json()["detail"]) == (502, app_module.ASK_FAILED)
    assert asker.state.llm.calls == 0
    last = ledger(owner)[-1]
    assert last.kind == "embedding" and last.spent_usd == last.reserved_usd > 0


class CountingServer:
    """A local server that stands in for the model's address: it counts the requests it gets
    and answers each with a server error, or too late. Nothing leaves the machine."""

    def __init__(self, mode: str) -> None:
        import http.server

        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the standard library's name
                server.requests += 1
                self.rfile.read(int(self.headers.get("content-length", 0)))
                if mode == "slow":
                    time.sleep(1.5)
                body = b'{"error": {"message": "unavailable"}}'
                self.send_response(500)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.requests = 0
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.mark.parametrize("mode", ["error", "slow"])
def test_the_real_answer_model_client_sends_a_failed_or_timed_out_call_once(
    asker, web_factory, folder, owner, monkeypatch, mode
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    server = CountingServer(mode)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", server.url)
        monkeypatch.setenv("OPENAI_API_BASE", server.url)
        llm = OpenAILLM(SecretStr("sk-test"), max_retries=0)
        llm._client.request_timeout = 0.5  # stands in for the 120 seconds
        asker.state.llm = llm
        response = ask(asker.client)
    finally:
        server.close()
    assert (response.status_code, response.json()["detail"]) == (502, app_module.ASK_FAILED)
    assert server.requests == 1
    (answer,) = [r for r in ledger(owner) if r.kind == "answer"]
    assert answer.spent_usd == answer.reserved_usd > 0


def test_a_session_never_receives_another_session_s_passages(
    asker, web_factory, folder, owner
) -> None:
    with Session(owner) as s, s.begin():
        s.add(WebSession(workspace_id=OTHER_SESSION, expires_at=T0 + timedelta(days=30)))
    store(folder, "theirs.pdf", PDF, web_factory, workspace=OTHER_SESSION)
    response = ask(asker.client)
    assert (response.status_code, response.json()["detail"]) == (409, app_module.NOTHING_STORED)
    store(folder, "mine.txt", b"The cooperative counted 41 members.", web_factory)
    body = ask(asker.client).json()
    assert {p["file_name"] for p in body["passages"]} == {"mine.txt"}


def test_an_empty_or_overlong_question_is_refused_and_not_counted(
    asker, web_factory, folder, owner
) -> None:
    store(folder, "report.pdf", PDF, web_factory)
    for question in ("   ", "x" * (app_module.MAX_QUESTION_CHARACTERS + 1)):
        assert ask(asker.client, question).status_code == 400
    with Session(owner) as s:
        assert s.get(WebSession, WORKSPACE).questions_used == 0
    assert ask(asker.client, "x" * app_module.MAX_QUESTION_CHARACTERS).status_code == 200


def test_no_question_answer_passage_or_file_name_reaches_the_logs(
    asker, web_factory, folder, caplog, capsys
) -> None:
    caplog.set_level(logging.DEBUG)
    words = {
        "question": "Quistrelquestion",
        "answer": "Ambrevoxanswer",
        "passage": "Pelloquinpassage",
        "name": "Fennomarkname",
    }
    store(folder, f"{words['name']}.txt", f"{words['passage']} counted 41.".encode(), web_factory)
    asker.state.llm.reply = cited_reply(f"{words['answer']} 41.", claim=f"{words['answer']}.")
    assert ask(asker.client, f"What did {words['question']} count?").status_code == 200
    asker.state.llm.error = LLMError("model call failed: APITimeoutError")
    ask(asker.client, f"Again, {words['question']}?")
    out = capsys.readouterr()
    logged = caplog.text + out.out + out.err
    for word in words.values():
        assert word not in logged


# --- the sample document: one source a question, never both ----------------------------------

SAMPLE = sessions.SAMPLE_WORKSPACE


def with_sample(tmp_path, owner, web_factory, folder) -> None:
    """The sample stored by the owner, as its ingest will, and a file of the session's own."""
    stored_as_owner(owner, tmp_path, SAMPLE)  # its file is named "web-sample.txt"
    store(folder, "mine.txt", b"The cooperative counted 41 members.", web_factory)


def files_in(body: dict) -> set[str]:
    return {p["file_name"] for p in body["passages"]}


def test_a_question_searches_the_session_s_own_files_by_default(
    asker, tmp_path, owner, web_factory, folder
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    assert files_in(ask(asker.client).json()) == {"mine.txt"}
    own = asker.client.post("/questions", json={"question": "Members?", "source": "own"})
    assert files_in(own.json()) == {"mine.txt"}


def test_a_sample_question_searches_the_sample_only(asker, tmp_path, owner, web_factory, folder):
    with_sample(tmp_path, owner, web_factory, folder)
    response = asker.client.post("/questions", json={"question": "Members?", "source": "sample"})
    assert response.status_code == 200 and files_in(response.json()) == {"web-sample.txt"}


def test_the_sample_can_be_asked_before_any_file_is_uploaded(asker, tmp_path, owner) -> None:
    stored_as_owner(owner, tmp_path, SAMPLE)
    assert ask(asker.client).status_code == 409  # own: nothing stored yet
    response = asker.client.post("/questions", json={"question": "Members?", "source": "sample"})
    assert response.status_code == 200


def test_a_sample_that_is_not_stored_is_refused_without_counting(asker, owner) -> None:
    response = asker.client.post("/questions", json={"question": "Members?", "source": "sample"})
    assert (response.status_code, response.json()["detail"]) == (409, app_module.NO_SAMPLE)
    with Session(owner) as s:
        assert s.get(WebSession, WORKSPACE).questions_used == 0


@pytest.mark.parametrize(
    "source",
    ["both", "own,sample", "OWN", "Sample", "", SAMPLE, "eval-golden", "redteam-a", OTHER, "*"],
)
def test_no_other_source_can_be_named_and_a_refusal_counts_and_spends_nothing(
    asker, tmp_path, owner, web_factory, folder, source
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    spend = len(ledger(owner))
    response = asker.client.post("/questions", json={"question": "Members?", "source": source})
    assert (response.status_code, response.json()["detail"]) == (400, app_module.BAD_SOURCE)
    with Session(owner) as s:
        assert s.get(WebSession, WORKSPACE).questions_used == 0
    assert len(ledger(owner)) == spend and asker.state.llm.calls == 0


def test_a_workspace_named_anywhere_else_in_a_question_is_ignored(
    asker, tmp_path, owner, web_factory, folder
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    stored_as_owner(owner, tmp_path, "eval-golden")
    response = asker.client.post(
        "/questions?workspace_id=eval-golden&source=sample",
        json={
            "question": "Members?",
            "workspace": "eval-golden",
            "workspace_id": SAMPLE,
            "sources": ["own", "sample"],
        },
        headers={"X-Workspace-Id": "eval-golden"},
    )
    assert response.status_code == 200 and files_in(response.json()) == {"mine.txt"}


def test_a_sample_question_counts_against_the_session_s_thirty(
    asker, tmp_path, owner, web_factory, folder
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    with Session(owner) as s, s.begin():
        s.get(WebSession, WORKSPACE).questions_used = 29
    sample = {"question": "Members?", "source": "sample"}
    assert asker.client.post("/questions", json=sample).status_code == 200  # the 30th
    for body in (sample, {"question": "Members?"}):
        response = asker.client.post("/questions", json=body)
        assert (response.status_code, response.json()["detail"]) == (
            429,
            "This session has used its 30 questions.",
        )


def test_a_sample_question_counts_against_the_session_s_rate(
    asker, tmp_path, owner, web_factory, folder
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    clock = asker.clock
    app.dependency_overrides[current_time] = lambda: clock["now"]
    sample = {"question": "Members?", "source": "sample"}
    assert asker.client.post("/questions", json=sample).status_code == 200
    clock["now"] += timedelta(milliseconds=2999)
    assert ask(asker.client).status_code == 429
    assert asker.client.post("/questions", json=sample).status_code == 429
    clock["now"] += timedelta(milliseconds=1)
    assert asker.client.post("/questions", json=sample).status_code == 200


def test_a_sample_question_is_capped_and_charged_to_the_asking_session(
    asker, tmp_path, owner, web_factory, folder
) -> None:
    with_sample(tmp_path, owner, web_factory, folder)
    sample = {"question": "Members?", "source": "sample"}
    before = len(ledger(owner))
    assert asker.client.post("/questions", json=sample).status_code == 200
    rows = ledger(owner)[before:]
    assert sorted(r.kind for r in rows) == ["answer", "embedding"]
    assert {r.workspace_id for r in rows} == {WORKSPACE}  # never charged to the sample
    spent(owner, "1.00")
    calls = asker.state.llm.calls
    response = asker.client.post("/questions", json=sample)
    assert (response.status_code, response.json()["detail"]) == (429, sessions.DAILY_CAP_REACHED)
    assert asker.state.llm.calls == calls


def test_the_sample_stays_read_only_to_the_web_login(tmp_path, owner, web_factory) -> None:
    stored_as_owner(owner, tmp_path, SAMPLE)
    before = count(owner, Chunk, workspace_id=SAMPLE)
    with pytest.raises(ValueError):
        sessions.delete_workspace(web_factory, SAMPLE)
    with web_factory() as s, s.begin():
        scope_to_workspace(s, SAMPLE)
        assert s.execute(delete(Chunk).where(Chunk.workspace_id == SAMPLE)).rowcount == 0
    with pytest.raises(DBAPIError), web_factory() as s, s.begin():
        scope_to_workspace(s, SAMPLE)
        s.execute(update(Chunk).where(Chunk.workspace_id == SAMPLE).values(text="changed"))
    assert count(owner, Chunk, workspace_id=SAMPLE) == before


# --- deleting a session ------------------------------------------------------------------------


def start(visitor: TestClient) -> tuple[str, dict[str, str]]:
    token = visitor.post("/sessions").json()["token"]
    return token.split(".")[0], {"X-Session-Token": token}


def upload_as(visitor: TestClient, headers: dict[str, str], name: str) -> None:
    files = {"file": (name, io.BytesIO(PDF), "application/pdf")}
    assert visitor.post("/uploads", files=files, headers=headers).status_code == 202


ROWS = (Document, Chunk, EmbeddingCacheEntry, IngestJob, WebSession)
MODELS = {m.__name__: m for m in ROWS}


def test_deleting_a_session_removes_only_its_own_rows_and_keeps_the_ledger(
    visitor, tmp_path, owner
) -> None:
    for kept in ("eval-golden", "redteam-a", SAMPLE):
        stored_as_owner(owner, tmp_path, kept)
    mine, my_headers = start(visitor)
    theirs, their_headers = start(visitor)
    upload_as(visitor, my_headers, "mine.pdf")
    upload_as(visitor, their_headers, "theirs.pdf")
    others = {
        (m.__name__, w): count(owner, m, workspace_id=w)
        for m in ROWS
        for w in ("eval-golden", "redteam-a", SAMPLE, theirs)
    }
    assert all(count(owner, m, workspace_id=mine) for m in ROWS)
    spend = len(ledger(owner))
    response = visitor.delete(
        f"/session?workspace_id={theirs}",  # another workspace named: ignored
        headers={**my_headers, "X-Workspace-Id": theirs},
    )
    assert (response.status_code, response.json()) == (200, {"deleted": True})
    assert all(count(owner, m, workspace_id=mine) == 0 for m in ROWS)
    assert {(m, w): count(owner, MODELS[m], workspace_id=w) for m, w in others} == others
    assert len(ledger(owner)) == spend and spend > 0  # the spend outlives the session


def test_a_deleted_session_s_token_no_longer_works(visitor, owner) -> None:
    _, headers = start(visitor)
    upload_as(visitor, headers, "mine.pdf")
    assert visitor.delete("/session", headers=headers).status_code == 200
    for response in (
        visitor.get("/jobs/1", headers=headers),
        visitor.post("/questions", json={"question": "Members?"}, headers=headers),
        visitor.post("/uploads", files={"file": ("a.pdf", io.BytesIO(PDF), "x")}, headers=headers),
        visitor.delete("/session", headers=headers),  # deleting twice: refused, harmless
    ):
        assert (response.status_code, response.json()["detail"]) == (401, sessions.SESSION_ENDED)


def test_deleting_twice_is_harmless(tmp_path, owner, web_factory) -> None:
    stored_as_owner(owner, tmp_path, "eval-golden")
    workspace = sessions.create_session(web_factory, SECRET, "a", T0).workspace
    assert sessions.delete_workspace(web_factory, workspace) is True
    assert sessions.delete_workspace(web_factory, workspace) is False
    assert count(owner, Chunk, workspace_id="eval-golden") > 0


def test_the_sweep_leaves_a_session_with_an_upload_in_progress_until_it_ends(
    owner, web_factory
) -> None:
    sessions.start_upload(web_factory, WORKSPACE, "a.pdf")  # queued
    with pytest.raises(sessions.WorkspaceBusy):
        sessions.delete_workspace(web_factory, WORKSPACE)
    assert count(owner, WebSession, workspace_id=WORKSPACE) == 1
    later = sessions.utc_now() + timedelta(days=2)
    assert sessions.sweep(web_factory, later).sessions_deleted == 0  # skipped, not failed
    finish_jobs(owner)
    assert sessions.sweep(web_factory, later).sessions_deleted == 1


def orphans(owner) -> int:
    """Rows of a web session's workspace whose session no longer exists (the sample aside)."""
    with Session(owner) as s:
        return s.scalar(
            text(
                "SELECT count(*) FROM (SELECT workspace_id FROM documents UNION ALL "
                "SELECT workspace_id FROM chunks UNION ALL SELECT workspace_id FROM "
                "embedding_cache UNION ALL SELECT workspace_id FROM ingest_jobs) AS rows "
                "WHERE workspace_id LIKE 'web-%' AND workspace_id <> :sample AND workspace_id "
                "NOT IN (SELECT workspace_id FROM web_sessions)"
            ),
            {"sample": SAMPLE},
        )


def test_a_delete_during_an_upload_ends_the_session_and_the_sweep_removes_it_after_the_job(
    visitor, tmp_path, owner, web_factory, folder
) -> None:
    stored_as_owner(owner, tmp_path, "eval-golden")
    mine, headers = start(visitor)
    saved = jobs.save_upload(io.BytesIO(PDF), "slow.pdf", folder)
    job_id = sessions.start_upload(web_factory, mine, saved.name)  # in progress
    response = visitor.delete("/session", headers=headers)
    assert (response.status_code, response.json()) == (
        202,
        {"deleted": False, "detail": sessions.DELETE_PENDING},
    )
    assert count(owner, WebSession, workspace_id=mine) == 1  # recorded, not yet deleted
    later = sessions.utc_now() + SECOND
    assert sessions.sweep(web_factory, later).sessions_deleted == 0  # the job still runs
    jobs.run_job(
        job_id,
        saved,
        mine,
        session_factory=web_factory,
        embedder=FakeEmbedder(),
        encoder=WordEncoder(),
    )  # the upload finishes and stores its file
    assert job(owner, job_id).status == "done"
    assert count(owner, Chunk, workspace_id=mine) > 0
    spend = len(ledger(owner))
    assert sessions.sweep(web_factory, later).sessions_deleted == 1
    assert all(count(owner, m, workspace_id=mine) == 0 for m in ROWS)
    assert orphans(owner) == 0
    assert count(owner, Chunk, workspace_id="eval-golden") > 0
    assert len(ledger(owner)) == spend and spend > 0  # the job's spend is kept


def test_a_session_asked_to_be_deleted_refuses_uploads_questions_and_a_second_delete(
    visitor, owner, web_factory
) -> None:
    mine, headers = start(visitor)
    sessions.start_upload(web_factory, mine, "slow.pdf")  # in progress
    assert visitor.delete("/session", headers=headers).status_code == 202
    for response in (
        visitor.post("/uploads", files={"file": ("b.pdf", io.BytesIO(PDF), "x")}, headers=headers),
        visitor.post("/questions", json={"question": "Members?"}, headers=headers),
        visitor.post("/questions", json={"question": "M?", "source": "sample"}, headers=headers),
        visitor.get("/jobs/1", headers=headers),
        visitor.delete("/session", headers=headers),
    ):
        assert (response.status_code, response.json()["detail"]) == (401, sessions.SESSION_ENDED)
    assert count(owner, IngestJob, workspace_id=mine) == 1  # no new job
    with Session(owner) as s:
        used = s.scalar(select(WebSession.questions_used).where(WebSession.workspace_id == mine))
    assert used == 0


def test_a_request_past_the_token_check_when_the_delete_lands_is_still_refused(
    owner, web_factory
) -> None:
    """The quota checks look at the session's own end time under its row lock, so an upload or
    question whose token was checked just before the delete cannot slip in after it."""
    sessions.start_upload(web_factory, WORKSPACE, "slow.pdf")
    now = sessions.utc_now()
    assert sessions.delete_session(web_factory, WORKSPACE, now) is False
    with pytest.raises(sessions.SessionInvalid):
        sessions.start_upload(web_factory, WORKSPACE, "late.pdf", now)
    with pytest.raises(sessions.SessionInvalid):
        sessions.start_question(web_factory, WORKSPACE, now)
    with pytest.raises(sessions.SessionInvalid):
        sessions.delete_session(web_factory, WORKSPACE, now)
    assert count(owner, IngestJob, workspace_id=WORKSPACE) == 1


def test_at_the_api_a_request_past_the_token_check_when_the_delete_lands_is_refused(
    client, owner, web_factory, folder
) -> None:
    """The client's token check is bypassed, as if the delete landed just after it."""
    store(folder, "mine.txt", b"The cooperative counted 41 members.", web_factory)
    sessions.start_upload(web_factory, WORKSPACE, "slow.pdf")  # in progress
    assert sessions.delete_session(web_factory, WORKSPACE, sessions.utc_now()) is False
    jobs_before = count(owner, IngestJob)
    for response in (post(client, "late.pdf", PDF), ask(client)):
        assert (response.status_code, response.json()["detail"]) == (401, sessions.SESSION_ENDED)
    assert count(owner, IngestJob) == jobs_before
    assert not list(folder.glob("*.pdf"))  # the refused upload's file is not kept


def test_a_delete_with_no_upload_in_progress_is_immediate(owner, web_factory) -> None:
    assert sessions.delete_session(web_factory, WORKSPACE, sessions.utc_now()) is True
    assert count(owner, WebSession) == 0


@pytest.mark.parametrize("workspace", [SAMPLE, "eval-golden", "redteam-a", "web-short"])
def test_the_visitor_s_delete_refuses_any_other_workspace(owner, web_factory, workspace) -> None:
    with pytest.raises(ValueError):
        sessions.delete_session(web_factory, workspace, sessions.utc_now())


def test_an_upload_arriving_during_a_delete_waits_and_is_then_refused(
    owner, web_factory, monkeypatch
) -> None:
    """The delete holds the session's row: an upload sent while it runs cannot slip a job in
    that the delete would miss (and whose file would then be stored with no session)."""
    monkeypatch.setattr(sessions, "_pause_while_locked", lambda: time.sleep(0.5))
    outcomes: dict[str, str] = {}

    def deleting() -> None:
        sessions.delete_workspace(web_factory, WORKSPACE)
        outcomes["delete"] = "done"

    def uploading() -> None:
        time.sleep(0.2)  # arrives while the delete holds the row
        try:
            sessions.start_upload(web_factory, WORKSPACE, "late.pdf")
            outcomes["upload"] = "passed"
        except sessions.SessionInvalid:
            outcomes["upload"] = "refused"

    threads = [threading.Thread(target=f) for f in (deleting, uploading)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert outcomes == {"delete": "done", "upload": "refused"}
    assert count(owner, IngestJob) == 0 and count(owner, WebSession) == 0


def test_the_sweep_skips_a_busy_session_and_still_deletes_the_others(owner, web_factory) -> None:
    busy = sessions.create_session(web_factory, SECRET, "a", T0 - timedelta(hours=30)).workspace
    idle = sessions.create_session(web_factory, SECRET, "b", T0 - timedelta(hours=25)).workspace
    sessions.start_upload(web_factory, busy, "a.pdf")  # the oldest, so swept first
    assert sessions.sweep(web_factory, T0).sessions_deleted == 1
    assert count(owner, WebSession, workspace_id=busy) == 1
    assert count(owner, WebSession, workspace_id=idle) == 0


def test_a_csv_passage_is_located_by_its_file_name_and_rows(asker, web_factory, folder) -> None:
    table = b"name,count\n" + b"".join(b"item%d,%d\n" % (n, n) for n in range(1, 6))
    store(folder, "prices.csv", table, web_factory)
    passages = ask(asker.client).json()["passages"]
    assert [p["location"] for p in passages] == ["prices.csv, rows 2-6"]
    assert passages[0]["file_name"] == "prices.csv"


# --- the page, the security headers and no CORS ---------------------------------------------------

# Pinned here as text, not imported, so any change to the policy fails this test.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
    "frame-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
EXPECTED_HEADERS = {
    "content-security-policy": CONTENT_SECURITY_POLICY,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cross-origin-resource-policy": "same-origin",
}
PAGE_FILES = {
    "index.html": b"<!doctype html><title>RAG Engine</title>",
    "favicon.svg": b"<svg xmlns='http://www.w3.org/2000/svg'/>",
    "font-licenses.txt": b"SIL OPEN FONT LICENSE",
    "package-licenses.txt": b"MIT License",
    "assets/index-abc123.js": b"console.log(1)",
    "assets/index-abc123.css": b"body{}",
    "assets/inter-latin-abc123.woff2": b"wOF2",
    "assets/notes.txt": b"a file type the page never serves",
    "secret.txt": b"outside the served paths",
    # Files named like the API's paths: they must never answer in place of the API.
    "sessions": b"page file",
    "uploads": b"page file",
    "questions": b"page file",
    "session": b"page file",
    "jobs/1": b"page file",
}


@pytest.fixture
def built(tmp_path):
    """A built page in a folder of its own, served in place of web/dist."""
    folder = tmp_path / "dist"
    for name, content in PAGE_FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    # A file of a served type just outside the page's folder: no path may reach it.
    (tmp_path / "private.js").write_bytes(b"outside the served paths")
    app.dependency_overrides[app_module.page_folder] = lambda: folder
    return folder


def test_the_page_and_its_files_are_served_at_the_root(client, built) -> None:
    for path, name, media_type, cache in [
        ("/", "index.html", "text/html; charset=utf-8", "no-cache"),
        ("/favicon.svg", "favicon.svg", "image/svg+xml", "no-cache"),
        ("/font-licenses.txt", "font-licenses.txt", "text/plain; charset=utf-8", "no-cache"),
        ("/package-licenses.txt", "package-licenses.txt", "text/plain; charset=utf-8", "no-cache"),
        (
            "/assets/index-abc123.js",
            "assets/index-abc123.js",
            "text/javascript; charset=utf-8",
            "public, max-age=31536000, immutable",
        ),
        (
            "/assets/index-abc123.css",
            "assets/index-abc123.css",
            "text/css; charset=utf-8",
            "public, max-age=31536000, immutable",
        ),
        (
            "/assets/inter-latin-abc123.woff2",
            "assets/inter-latin-abc123.woff2",
            "font/woff2",
            "public, max-age=31536000, immutable",
        ),
    ]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.content == PAGE_FILES[name]
        assert response.headers["content-type"] == media_type
        assert response.headers["cache-control"] == cache
        head = client.head(path)
        assert (head.status_code, head.content) == (200, b""), path
        assert head.headers["content-type"] == media_type


@pytest.mark.parametrize(
    "path",
    [
        "/index.html",
        "/secret.txt",
        "/assets/notes.txt",
        "/assets/missing.js",
        "/assets/.hidden.js",
        "/assets/..%5Csecret.txt",
        "/assets/..%5C..%5Cpyproject.toml",
        "/assets/%2E%2E%2Fsecret.txt",
        "/assets/../secret.txt",
        "/assets/..%5C..%5Cprivate.js",
        "/assets/..%2F..%2Fprivate.js",
        "/assets/%2E%2E%5C%2E%2E%5Cprivate.js",
        "/jobs",
        "/anything",
    ],
)
def test_nothing_outside_the_built_page_s_own_files_is_served(client, built, path) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert b"outside the served paths" not in response.content
    assert b"never serves" not in response.content


def test_every_api_path_still_answers_and_is_not_shadowed_by_the_page(visitor, built) -> None:
    started = visitor.post("/sessions")
    assert started.status_code == 201 and set(started.json()) == {"token", "expires_at"}
    token = {"X-Session-Token": started.json()["token"]}
    uploaded = visitor.post(
        "/uploads",
        files={"file": ("report.pdf", io.BytesIO(PDF), "application/pdf")},
        headers=token,
    )
    assert uploaded.status_code == 202 and uploaded.json()["status"] == "queued"
    job_id = uploaded.json()["job_id"]
    seen = visitor.get(f"/jobs/{job_id}", headers=token)
    assert seen.status_code == 200 and seen.json()["job_id"] == job_id
    asked = visitor.post("/questions", json={"question": "Why?", "source": "x"}, headers=token)
    assert (asked.status_code, asked.json()["detail"]) == (400, app_module.BAD_SOURCE)
    listed = visitor.get("/uploads", headers=token)
    assert listed.status_code == 200 and [f["job_id"] for f in listed.json()["uploads"]] == [job_id]
    # A GET on any other API path is still the API's refusal, never a page file.
    assert visitor.get("/session", headers=token).json()["files_used"] == 1
    for path in ("/sessions", "/questions"):
        response = visitor.get(path, headers=token)
        assert response.status_code == 405, path
        assert b"page file" not in response.content
    assert visitor.delete("/session", headers=token).json()["deleted"] is True


def test_every_response_carries_the_exact_security_headers(
    client, built, folder, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "MAX_REQUEST_BYTES", 500)
    responses = {
        "the page": client.get("/"),
        "a script": client.get("/assets/index-abc123.js"),
        "an API reply": client.get("/jobs/999"),
        "a refused method": client.get("/sessions"),
        "an unknown path": client.get("/anything"),
        "a request over the size limit": post(client, "big.txt", b"word " * 200),
    }
    app.dependency_overrides[current_workspace] = lambda: WORKSPACE

    def broken_factory():
        raise RuntimeError("broken")

    app.dependency_overrides[web_state] = lambda: WebState(
        broken_factory, FakeEmbedder(), folder, SECRET, FakeLLM()
    )
    responses["an unexpected error"] = client.get("/jobs/1")
    assert responses["an unexpected error"].status_code == 500
    assert responses["a request over the size limit"].status_code == 413
    for name, response in responses.items():
        sent = {key: response.headers.get(key) for key in EXPECTED_HEADERS}
        assert sent == EXPECTED_HEADERS, name


def test_no_cors_header_is_ever_sent(visitor, built) -> None:
    origin = {"Origin": "https://evil.example"}
    preflight = {
        **origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-session-token",
    }
    responses = [
        visitor.get("/", headers=origin),
        visitor.post("/sessions", headers=origin),
        visitor.get("/jobs/1", headers=origin),
        visitor.options("/sessions", headers=preflight),
        visitor.options("/questions", headers=preflight),
        visitor.options("/", headers=preflight),
    ]
    for response in responses:
        assert not [key for key in response.headers if key.lower().startswith("access-control-")]
    assert all(response.status_code == 405 for response in responses[3:])


def test_the_api_starts_and_answers_when_the_page_has_not_been_built(
    web_factory, folder, tmp_path
) -> None:
    state = WebState(web_factory, FakeEmbedder(), folder, SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[app_module.page_folder] = lambda: tmp_path / "never-built"
    try:
        with TestClient(app, raise_server_exceptions=False) as started:  # runs the start-up
            assert started.post("/sessions").status_code == 201
            page = started.get("/")
            assert (page.status_code, page.json()["detail"]) == (404, app_module.PAGE_NOT_BUILT)
            assert page.headers["content-security-policy"] == CONTENT_SECURITY_POLICY
            assert started.get("/assets/index-abc123.js").status_code == 404
            assert started.get("/favicon.svg").status_code == 404
            assert started.get("/font-licenses.txt").status_code == 404
            assert started.get("/package-licenses.txt").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_the_real_page_folder_is_web_dist() -> None:
    assert app_module.PAGE_FOLDER == Path(app_module.__file__).resolve().parents[2] / "web" / "dist"


# --- the browser's copy of the upload rules ---------------------------------------------------

# The page refuses a file of a type not accepted, or over the size limit, before sending it, so
# the visitor need not wait for an obvious refusal. The API checks again and is the authority.
# These tests read the page's copy and fail if it differs from the API's, in either direction.
BROWSER_CLIENT = Path(__file__).resolve().parents[1] / "web" / "src" / "api.ts"


def browser_constant(name: str) -> str:
    """The value of ``export const NAME = ...`` in the page's client, as written."""
    found = re.findall(rf"^export const {name} = (.+)$", BROWSER_CLIENT.read_text("utf-8"), re.M)
    assert len(found) == 1, f"{name} is not defined once in {BROWSER_CLIENT.name}"
    return found[0].strip()


def browser_string(name: str) -> str:
    value = browser_constant(name)
    assert value[0] == value[-1] == "'" and "\\" not in value, f"{name} is not a plain string"
    return value[1:-1]


def browser_number(name: str) -> int:
    value = browser_constant(name)
    assert value.isdigit(), f"{name} is not a plain number"
    return int(value)


def test_the_browser_accepts_exactly_the_api_extensions() -> None:
    listed = re.fullmatch(r"\[(.*)\]", browser_constant("ACCEPTED_EXTENSIONS"))
    assert listed is not None
    extensions = [item.strip().strip("'") for item in listed.group(1).split(",")]
    assert sorted(extensions) == sorted(jobs.UPLOAD_FORMATS)
    assert len(extensions) == len(set(extensions))


def test_the_browser_size_limit_is_the_api_limit() -> None:
    assert browser_constant("MAX_UPLOAD_BYTES") == "MAX_UPLOAD_MB * 2 ** 20"
    assert browser_number("MAX_UPLOAD_MB") * 2**20 == jobs.MAX_UPLOAD_BYTES


def test_the_browser_refuses_in_the_api_words() -> None:
    assert browser_string("TYPE_NOT_ACCEPTED") == f"This file type is not accepted. {jobs.ACCEPTED}"
    assert browser_string("TOO_LARGE") == app_module.TOO_LARGE
    with pytest.raises(jobs.UploadRefused) as type_refused:
        jobs.declared_format("tool.exe")
    assert str(type_refused.value) == browser_string("TYPE_NOT_ACCEPTED")


def test_the_limits_the_page_shows_are_the_api_limits() -> None:
    assert browser_number("MAX_PDF_PAGES") == jobs.MAX_PDF_PAGES
    assert browser_number("MAX_FILES") == sessions.MAX_FILES


def test_the_browser_reads_extensions_as_the_api_does() -> None:
    """The page's tests (web/src/test/api.test.ts) hold these same names with these verdicts, so
    the page refuses none the API would accept."""
    accepted = ["REPORT.PDF", "notes.markdown", "C:\\docs\\  notes.htm", "a.tar.csv"]
    accepted += ["a" * 240 + extension for extension in jobs.UPLOAD_FORMATS]
    refused = ["tool.exe", "README", ".pdf", "C:\\docs\\.pdf", "a.pdf.", "a.p\u200bdf"]
    refused += ["notes.htm\u200b", "a" * 240 + ".exe", "a" * 240]
    refused += ["a" * 196 + ".pdfxyz"]  # cut at 200 characters, it would end in .pdf
    for name in accepted:
        jobs.declared_format(name)
    for name in refused:
        with pytest.raises(jobs.UploadRefused):
            jobs.declared_format(name)


def test_a_long_name_goes_through_the_api_whole(client) -> None:
    name = "Quarterly report " * 14 + ".txt"
    job_id = post(client, name, b"The cooperative counted 41 members.").json()["job_id"]
    seen = client.get(f"/jobs/{job_id}").json()
    assert (seen["status"], seen["file_name"]) == ("done", name)


def test_the_session_s_use_is_what_its_quotas_count(asker, folder, web_factory) -> None:
    def used() -> tuple[int, int]:
        body = asker.client.get("/session").json()
        assert set(body) == {"expires_at", "files_used", "questions_used"}
        return body["files_used"], body["questions_used"]

    assert used() == (0, 0)
    post(asker.client, "fake.pdf", b"not a pdf")  # its job fails, and it still counts
    post(asker.client, "tool.exe", b"MZ")  # refused at once: it does not
    assert used() == (1, 0)
    store(folder, "report.pdf", PDF, web_factory)
    assert ask(asker.client).status_code == 200
    empty = asker.client.post("/questions", json={"question": " ", "source": "own"})
    assert empty.status_code == 400  # refused: it does not count
    assert used() == (1, 1)


def test_the_browser_knows_the_session_limits_and_caps_in_the_api_words() -> None:
    """The page draws its meters, disables a control at its limit and recognises a spending
    limit from these; the API's own refusals stay the authority."""
    assert browser_number("MAX_QUESTIONS") == sessions.MAX_QUESTIONS
    assert browser_string("FILES_USED") == f"This session has used its {sessions.MAX_FILES} files."
    assert (
        browser_string("QUESTIONS_USED")
        == f"This session has used its {sessions.MAX_QUESTIONS} questions."
    )
    assert browser_string("DAILY_CAP_REACHED") == sessions.DAILY_CAP_REACHED
    assert browser_string("TOTAL_CAP_REACHED") == sessions.TOTAL_CAP_REACHED


def test_the_browser_says_when_files_are_deleted_and_names_the_sample_as_the_api_has_them() -> None:
    hours = sessions.SESSION_LIFETIME.total_seconds() / 3600
    assert hours == int(hours)
    deleted = browser_string("FILES_DELETED")
    assert f"deleted {int(hours)} hours after the session starts" in deleted
    assert "at once if you press Delete session" in deleted  # the button the page shows
    # The API answers sample questions from NIST.AI.100-1.pdf; the page names that document.
    assert jobs.SAMPLE_FILE.name == "NIST.AI.100-1.pdf"
    assert browser_string("SAMPLE_DOCUMENT") == "NIST AI 100-1, the AI Risk Management Framework"


# --- the real API's replies, captured for the browser's tests --------------------------------

# The browser's tests use a fake API written by hand. So that a change in a real reply cannot
# pass unnoticed, this test drives the real app through all seven endpoints, with the fake model
# and embedder, and keeps each reply in a fixture the browser's tests read too: there, every
# captured reply must pass the client's own checks, and every hand-written fake must have the
# shape of a real one. Here, the live replies must have the shapes the fixture holds.
# After a deliberate change to a reply, rewrite the fixture with UPDATE_API_REPLIES=1.
API_REPLIES = Path(__file__).resolve().parents[1] / "web" / "src" / "test" / "api-replies.json"
ENDPOINTS = {
    "POST /sessions",
    "POST /uploads",
    "GET /uploads",
    "GET /session",
    "GET /jobs/{job_id}",
    "POST /questions",
    "DELETE /session",
}
CAPTURED_TOKEN = "captured-token"
CAPTURED_EXPIRY = "2099-01-01T00:00:00+00:00"


def reply_shape(value: object) -> object:
    """A reply's shape: its keys and value types, with an array's element shapes as a set."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        shapes = {json.dumps(reply_shape(item), sort_keys=True) for item in value}
        return {"array of": sorted(shapes)}
    assert isinstance(value, dict)
    return {key: reply_shape(item) for key, item in sorted(value.items())}


def capture_api_replies(web_factory, tmp_path) -> list[dict]:
    llm = FakeLLM(
        reply={
            "answer": "The cooperative counted 41 members.",
            "claims": [
                {"claim": "The cooperative counted 41 members.", "source": 1, "page": WRONG_PAGE},
                {"claim": "A claim naming a passage it was not given.", "source": 99, "page": 1},
            ],
        }
    )
    state = WebState(web_factory, FakeEmbedder(), tmp_path / "uploads", SECRET, llm)
    captured: list[dict] = []
    job_ids: dict[int, int] = {}

    def keep(endpoint: str, case: str, response) -> dict:
        body = response.json()

        def steady(value):
            if isinstance(value, dict):
                out = {}
                for key, item in value.items():
                    if key == "token":
                        out[key] = CAPTURED_TOKEN
                    elif key == "expires_at":
                        out[key] = CAPTURED_EXPIRY
                    elif key == "job_id":
                        out[key] = job_ids.setdefault(item, len(job_ids) + 1)
                    else:
                        out[key] = steady(item)
                return out
            return [steady(item) for item in value] if isinstance(value, list) else value

        captured.append(
            {
                "endpoint": endpoint,
                "status": response.status_code,
                "case": case,
                "body": steady(body),
            }
        )
        return body

    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_time] = sessions.utc_now
    try:
        with TestClient(app, raise_server_exceptions=False) as http:
            token = keep("POST /sessions", "started", http.post("/sessions"))["token"]
            mine = {"X-Session-Token": token}
            question = {"question": "What did the cooperative count?", "source": "own"}
            keep(
                "POST /questions",
                "nothing stored yet",
                http.post("/questions", json=question, headers=mine),
            )
            stored = keep(
                "POST /uploads",
                "queued",
                http.post(
                    "/uploads", files={"file": ("report.pdf", PDF, "application/pdf")}, headers=mine
                ),
            )["job_id"]
            keep("GET /jobs/{job_id}", "done", http.get(f"/jobs/{stored}", headers=mine))
            failed = http.post(
                "/uploads",
                files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
                headers=mine,
            )
            keep(
                "GET /jobs/{job_id}",
                "failed",
                http.get(f"/jobs/{failed.json()['job_id']}", headers=mine),
            )
            sessions.start_upload(web_factory, token.split(".")[0], "slow.pdf")  # still queued
            keep("GET /uploads", "files stored and queued", http.get("/uploads", headers=mine))
            with web_factory() as session, session.begin():
                session.execute(delete(IngestJob).where(IngestJob.file_name == "slow.pdf"))
            keep("GET /jobs/{job_id}", "not this session's", http.get("/jobs/999999", headers=mine))
            keep(
                "POST /uploads",
                "type not accepted",
                http.post(
                    "/uploads",
                    files={"file": ("tool.exe", b"MZ", "application/octet-stream")},
                    headers=mine,
                ),
            )
            keep(
                "POST /questions", "answered", http.post("/questions", json=question, headers=mine)
            )
            keep(
                "POST /questions", "too soon", http.post("/questions", json=question, headers=mine)
            )
            keep("GET /session", "in use", http.get("/session", headers=mine))
            keep("DELETE /session", "deleted", http.delete("/session", headers=mine))
            keep("GET /session", "session ended", http.get("/session", headers=mine))
            keep("GET /uploads", "session ended", http.get("/uploads", headers=mine))
            keep("GET /jobs/{job_id}", "session ended", http.get(f"/jobs/{stored}", headers=mine))
            busy = http.post("/sessions").json()["token"]
            sessions.start_upload(web_factory, busy.split(".")[0], "slow.pdf")  # still in progress
            keep(
                "DELETE /session",
                "upload in progress",
                http.delete("/session", headers={"X-Session-Token": busy}),
            )
    finally:
        app.dependency_overrides.clear()
    return captured


def test_the_browser_fixture_holds_the_real_api_replies(web_factory, tmp_path, owner) -> None:
    captured = capture_api_replies(web_factory, tmp_path)
    assert {entry["endpoint"] for entry in captured} == ENDPOINTS
    statuses = [(entry["case"], entry["status"]) for entry in captured]
    assert statuses == [
        ("started", 201),
        ("nothing stored yet", 409),
        ("queued", 202),
        ("done", 200),
        ("failed", 200),
        ("files stored and queued", 200),
        ("not this session's", 404),
        ("type not accepted", 400),
        ("answered", 200),
        ("too soon", 429),
        ("in use", 200),
        ("deleted", 200),
        ("session ended", 401),
        ("session ended", 401),
        ("session ended", 401),
        ("upload in progress", 202),
    ]
    answered = next(entry["body"] for entry in captured if entry["case"] == "answered")
    assert [claim["passage"] for claim in answered["claims"]] == [1, None]  # both forms captured
    if os.environ.get("UPDATE_API_REPLIES") == "1":
        API_REPLIES.write_text(
            json.dumps(
                {
                    "about": "The real API's replies, captured by tests/test_api.py. "
                    "Rewrite with UPDATE_API_REPLIES=1 after a deliberate change.",
                    "replies": captured,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    kept = json.loads(API_REPLIES.read_text("utf-8"))["replies"]

    def shapes(entries):
        return [(e["endpoint"], e["status"], e["case"], reply_shape(e["body"])) for e in entries]

    assert shapes(kept) == shapes(captured), (
        "A reply of the real API no longer has the shape the browser's tests were written "
        "against. Update the client and its tests, then rewrite the fixture with "
        "UPDATE_API_REPLIES=1."
    )


# --- a missing setting stops the start with a plain sentence --------------------------------------


def start_the_server(monkeypatch: pytest.MonkeyPatch, make_state) -> str:
    """Start the app under uvicorn, with ``make_state`` for ``web_state``; return what it logs."""
    monkeypatch.setitem(app.dependency_overrides, web_state, make_state)
    monkeypatch.setattr(app.state, "missing_setting", None, raising=False)
    lines: list[str] = []
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    monkeypatch.setattr(
        logging.getLogger("uvicorn.error"), "error", lambda text, *a, **k: lines.append(str(text))
    )
    with pytest.raises(SystemExit):  # uvicorn gives up when the start-up fails
        server.run()
    assert server.started is False
    return "\n".join(lines)


@pytest.mark.parametrize("line", ["OPENAI_API_KEY=", ""])
def test_a_blank_or_missing_openai_key_stops_the_start_in_plain_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(line + "\n", encoding="utf-8")
    monkeypatch.setattr("src.api.app.get_settings", lambda: Settings(_env_file=env_file))
    shown = start_the_server(monkeypatch, web_state.__wrapped__)
    assert shown.splitlines()[0] == (
        "OPENAI_API_KEY is not set. Put your OpenAI API key in .env: the app does not start "
        "without one."
    )
    assert "Traceback" not in shown and "File " not in shown


def test_any_other_start_up_failure_still_shows_where_it_happened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken():
        raise RuntimeError("a made-up fault")

    assert "Traceback" in start_the_server(monkeypatch, broken)
