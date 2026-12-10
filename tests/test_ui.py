"""The browser UI (src/ui/app.py), run with Streamlit's headless test runner and a fake API.
Free: no server, no model, no network. One test also drives the UI's HTTP client against the
real API app, with a fake model and a fake embedder, on a throwaway database."""

import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import src.api.sessions as sessions
from src.api.app import ASK_FAILED, WebState, app, current_time, web_state
from src.ui.app import (
    DELETED,
    SAMPLE_EXAMPLE,
    UNREACHABLE,
    UNREADABLE_REPLY,
    ApiError,
    Deleted,
    HttpApi,
)
from tests.test_api import PDF, SECRET, FakeLLM
from tests.test_api_jobs import FakeEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
UI = str(REPO_ROOT / "src" / "ui" / "app.py")

pytestmark = pytest.mark.usefixtures("no_network")

# The page, run through the module's own main(), so the page and these tests share one
# ApiError class (a file run as a script would define its own).
PAGE = """
from src.ui.app import main

main()
"""

# Text that would become a link, an image or a tag if it were rendered as Markdown or HTML.
HOSTILE = (
    "[click here](https://evil.example/steal)",
    "https://evil.example/bare",
    "![pixel](https://evil.example/pixel.png)",
    '<img src="https://evil.example/img.png">',
    "<b>bold</b> <a href='https://evil.example/a'>a</a>",
)


# Elements whose words Streamlit renders as Markdown: only the UI's own fixed words go there.
MARKDOWN_KINDS = {"markdown", "title", "header", "subheader", "caption"}


def hostile(label: str) -> str:
    return f"{label}: " + " ".join(HOSTILE)


class FakeApi:
    """The API, without a server. Each method records its call; ``errors`` maps a method's name
    to the ApiError it raises; ``pages`` is the pages done the job reports, one value a check."""

    def __init__(self, reply: dict | None = None, pages=(10,), total: int = 10) -> None:
        self.reply = reply or answer_reply("The cooperative counted 41 members.")
        self.pages, self.total = list(pages), total
        self.calls: list[tuple] = []
        self.errors: dict[str, ApiError] = {}
        self.job_name = "report.pdf"
        self.job_error: str | None = None
        self.deleted = Deleted(True, DELETED)

    def _record(self, name: str, *args) -> None:
        self.calls.append((name, *args))
        if name in self.errors:
            raise self.errors[name]

    def start_session(self, address: str | None = None) -> str:
        self._record("start_session", address)
        return "token"

    def upload(self, token: str, name: str, content: bytes) -> int:
        self._record("upload", token, name)
        return 1

    def job(self, token: str, job_id: int) -> dict:
        self._record("job", token, job_id)
        done = self.pages.pop(0) if self.pages else self.total
        finished = not self.pages and done >= self.total
        status = ("failed" if self.job_error else "done") if finished else "running"
        return {
            "job_id": job_id,
            "file_name": self.job_name,
            "status": status,
            "pages_done": done,
            "pages_total": self.total,
            "error": self.job_error,
        }

    def ask(self, token: str, question: str, source: str) -> dict:
        self._record("ask", token, question, source)
        return self.reply

    def delete(self, token: str) -> Deleted:
        self._record("delete", token)
        return self.deleted

    def named(self, name: str) -> list[tuple]:
        return [call for call in self.calls if call[0] == name]


def answer_reply(
    answer: str,
    claim: str = "41 members.",
    text: str = "It counted 41 members.",
    file_name: str = "report.pdf",
) -> dict:
    return {
        "answer": answer,
        "abstained": False,
        "claims_unreadable": False,
        "claims": [{"text": claim, "passage": 1}, {"text": "An unlinked claim.", "passage": None}],
        "passages": [
            {"number": 1, "file_name": file_name, "location": "page 2", "text": text},
            {"number": 2, "file_name": "other.txt", "location": "", "text": "Uncited passage."},
        ],
    }


def page(api: FakeApi) -> AppTest:
    at = AppTest.from_string(PAGE, default_timeout=30)
    at.session_state["api"] = api
    return at.run()


def elements(node):
    """Every element on the page, blocks included, depth first."""
    for child in getattr(node, "children", {}).values():
        yield child
        yield from elements(child)


def texts(at: AppTest) -> list[str]:
    return [element.value for element in at.text]


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


# --- plain text only -------------------------------------------------------------------------


NOT_PLAIN = {"imgs", "image", "html", "link_button", "page_link", "iframe"}


def assert_plain_only(at: AppTest) -> None:
    """Nothing hostile outside ``st.text``, no image, HTML or link element, and the elements that
    do render Markdown hold only the UI's own fixed words."""
    every = list(elements(at.main))
    assert not {getattr(e, "type", "") for e in every} & NOT_PLAIN
    for element in every:
        if getattr(element, "type", "") in ("text", "file_uploader"):
            continue  # st.text renders no Markdown and no HTML; the uploader holds no reply
        rendered = str(getattr(element, "proto", ""))
        assert "evil.example" not in rendered and "<img" not in rendered, element.type
    own = [e.value for e in every if getattr(e, "type", "") in MARKDOWN_KINDS]
    assert own and not any("](" in m or "http" in m or "<" in m for m in own)


def test_links_images_and_tags_from_the_api_are_shown_as_plain_text_only() -> None:
    reply = answer_reply(
        hostile("answer"),
        claim=hostile("claim"),
        text=hostile("passage"),
        file_name=hostile("file"),
    )
    reply["passages"][0]["location"] = hostile("location")
    api = FakeApi(reply, pages=(5, 10))
    api.job_name = hostile("uploaded name")
    at = page(api)
    at.text_input[0].input(hostile("question"))
    button(at, "Ask about my files").click().run()
    assert_plain_only(at)
    at.file_uploader[0].set_value(("x.pdf", PDF, "application/pdf"))
    button(at, "Upload").click().run()
    assert at.get("progress")  # checked while the upload runs, too
    assert_plain_only(at)
    at.run()  # the upload ends and its name is listed
    assert_plain_only(at)
    api.errors["ask"] = ApiError(429, hostile("refusal"))
    button(at, "Ask about my files").click().run()
    assert_plain_only(at)

    shown = "\n".join(texts(at))
    for label in (
        "answer",
        "claim",
        "passage",
        "file",
        "location",
        "uploaded name",
        "refusal",
    ):
        assert hostile(label) in shown, label  # each one there, as text, unchanged


def test_the_ui_renders_every_text_from_the_api_with_st_text_only() -> None:
    """A guard on the code itself: no call renders Markdown or HTML from a variable."""
    source = Path(UI).read_text(encoding="utf-8")
    for forbidden in (
        "st.write(",
        "st.markdown(",
        "unsafe_allow_html",
        "st.html(",
        "st.image(",
        "st.link_button(",
        "st.error(",
        "st.warning(",
        "st.info(",
        "st.success(",
    ):
        assert forbidden not in source, forbidden


# --- uploads ---------------------------------------------------------------------------------


def test_progress_rises_page_by_page_during_an_upload_and_the_file_is_then_listed() -> None:
    api = FakeApi(pages=(0, 3, 7, 10), total=10)
    at = page(api)
    at.file_uploader[0].set_value(("report.pdf", PDF, "application/pdf"))
    button(at, "Upload").click().run()
    seen = [at.get("progress")[0].value]
    for _ in range(2):
        at.run()  # each run is one progress check, as each second is in the browser
        seen.append(at.get("progress")[0].value)
    assert seen == [0, 30, 70]
    assert button(at, "Upload").disabled  # one upload at a time
    at.run()  # the last check: done
    assert not at.get("progress")
    assert "report.pdf" in texts(at)
    assert [c[0] for c in api.calls] == ["start_session", "upload", "job", "job", "job", "job"]


@pytest.mark.parametrize(
    ("method", "status", "message"),
    [
        ("upload", 429, "This session has used its 5 files."),
        ("upload", 429, "Another file is still being processed. Please wait for it."),
        ("upload", 400, "This file type is not accepted."),
        ("upload", 413, "The file is too large. The limit is 20 MB."),
        ("start_session", 429, "Too many new sessions from your network in the past hour."),
        ("ask", 429, "This session has used its 30 questions."),
        ("ask", 429, "Please wait a few seconds between questions."),
        ("ask", 429, sessions.DAILY_CAP_REACHED),
        ("ask", 429, sessions.TOTAL_CAP_REACHED),
        ("ask", 409, "There are no files in this session yet."),
    ],
)
def test_each_refusal_is_shown_in_the_api_s_own_plain_words(method, status, message) -> None:
    api = FakeApi()
    api.errors[method] = ApiError(status, message)
    at = page(api)
    if method == "ask":
        at.text_input[0].input("Members?")
        button(at, "Ask about my files").click().run()
    else:
        at.file_uploader[0].set_value(("report.pdf", PDF, "application/pdf"))
        button(at, "Upload").click().run()
    assert message in texts(at)
    assert not at.exception


def test_a_file_refused_by_its_job_shows_the_job_s_plain_reason() -> None:
    api = FakeApi(pages=(10,))
    api.job_error = "This file would take the session past its 500 PDF pages (12 left)."
    at = page(api)
    at.file_uploader[0].set_value(("report.pdf", PDF, "application/pdf"))
    button(at, "Upload").click().run()
    assert api.job_error in texts(at)
    assert "report.pdf" not in texts(at)


# --- questions ------------------------------------------------------------------------------


def test_the_answer_area_shows_the_answer_but_not_the_question() -> None:
    at = page(FakeApi())
    at.text_input[0].input("What did it count, exactly?")
    button(at, "Ask about my files").click().run()
    shown = texts(at)
    assert "The cooperative counted 41 members." in shown  # the answer is shown
    assert not any("What did it count, exactly?" in value for value in shown)
    assert at.text_input[0].value == "What did it count, exactly?"  # only in the input box


def test_each_claim_is_shown_beside_its_passage_with_the_file_name_and_pages() -> None:
    at = page(FakeApi())
    at.text_input[0].input("What did it count?")
    button(at, "Ask about my files").click().run()
    rows = [
        [[t.value for t in column.text] for column in block.children.values()]
        for block in elements(at.main)
        if getattr(block, "type", "") == "flex_container"
        and [getattr(c, "type", "") for c in block.children.values()] == ["column", "column"]
    ]
    claim, beside = next(row for row in rows if row[0] == ["41 members."])
    assert beside == [
        "Passage 1",
        "report.pdf",
        "page 2",
        "It counted 41 members.",
    ]
    assert "This claim names no passage it was given." in texts(at)


def test_the_sample_button_asks_the_sample_with_no_upload() -> None:
    api = FakeApi()
    at = page(api)
    button(at, "Try the sample document").click().run()
    assert api.named("ask") == [("ask", "token", SAMPLE_EXAMPLE, "sample")]
    assert not api.named("upload")
    assert "The cooperative counted 41 members." in texts(at)
    at.text_input[0].input("Who wrote it?")
    button(at, "Try the sample document").click().run()
    assert api.named("ask")[-1] == ("ask", "token", "Who wrote it?", "sample")
    assert len(api.named("start_session")) == 1


def test_my_files_button_asks_the_session_s_own_files() -> None:
    api = FakeApi()
    at = page(api)
    at.text_input[0].input("Members?")
    button(at, "Ask about my files").click().run()
    assert api.named("ask") == [("ask", "token", "Members?", "own")]


def test_an_empty_question_is_not_sent() -> None:
    api = FakeApi()
    at = page(api)
    button(at, "Ask about my files").click().run()
    assert not api.calls
    assert "Type a question first." in texts(at)


def test_a_model_error_shows_the_plain_message() -> None:
    api = FakeApi()
    api.errors["ask"] = ApiError(502, ASK_FAILED)
    at = page(api)
    at.text_input[0].input("Members?")
    button(at, "Ask about my files").click().run()
    assert ASK_FAILED in texts(at)
    assert not at.exception


def test_opening_the_page_starts_no_session() -> None:
    api = FakeApi()
    at = page(api)
    assert not api.calls
    assert not [b for b in at.button if b.label == "Delete my files"]


# --- deleting --------------------------------------------------------------------------------


def started(api: FakeApi) -> AppTest:
    at = page(api)
    at.text_input[0].input("Members?")
    button(at, "Ask about my files").click().run()
    return at


def test_the_delete_button_deletes_and_forgets_the_session() -> None:
    api = FakeApi()
    at = started(api)
    button(at, "Delete my files").click().run()
    assert api.named("delete") == [("delete", "token")]
    assert DELETED in texts(at)
    assert at.session_state["token"] is None
    assert not [b for b in at.button if b.label == "Delete my files"]
    assert "The cooperative counted 41 members." not in texts(at)


def test_a_delete_during_an_upload_shows_the_api_s_plain_message() -> None:
    api = FakeApi()
    api.deleted = Deleted(False, sessions.DELETE_PENDING)
    at = started(api)
    button(at, "Delete my files").click().run()
    assert sessions.DELETE_PENDING in texts(at)
    assert at.session_state["token"] is None


def test_an_ended_session_is_forgotten_and_the_next_action_starts_a_new_one() -> None:
    api = FakeApi()
    at = started(api)
    api.errors["ask"] = ApiError(401, sessions.SESSION_ENDED)
    button(at, "Ask about my files").click().run()
    assert sessions.SESSION_ENDED in texts(at)
    assert at.session_state["token"] is None
    del api.errors["ask"]
    button(at, "Ask about my files").click().run()
    assert len(api.named("start_session")) == 2


# --- the HTTP client ---------------------------------------------------------------------------


def test_the_visitor_s_address_goes_with_the_first_request(monkeypatch) -> None:
    import src.ui.app as ui

    monkeypatch.setattr(ui, "visitor_address", lambda: "198.51.100.7")
    api = FakeApi()
    at = page(api)
    button(at, "Try the sample document").click().run()
    assert api.named("start_session") == [("start_session", "198.51.100.7")]


def test_the_http_client_sends_the_visitor_s_address_only_when_there_is_one() -> None:
    import httpx

    seen: list[str | None] = []

    def reply(request):
        seen.append(request.headers.get("X-Visitor-Address"))
        return httpx.Response(201, json={"token": "t", "expires_at": "x"})

    api = HttpApi(client=httpx.Client(transport=httpx.MockTransport(reply), base_url="http://x"))
    api.start_session("198.51.100.7")
    api.start_session(None)
    assert seen == ["198.51.100.7", None]


def test_the_http_client_turns_failures_into_plain_words() -> None:
    import httpx

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    offline = HttpApi(
        client=httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://x")
    )
    with pytest.raises(ApiError) as error:
        offline.start_session()
    assert (error.value.status, error.value.message) == (0, UNREACHABLE)
    for reply in (
        httpx.Response(500, text="<html>trace</html>"),
        httpx.Response(422, json={"detail": [{"loc": ["body"]}]}),
    ):
        api = HttpApi(
            client=httpx.Client(
                transport=httpx.MockTransport(lambda r, reply=reply: reply), base_url="http://x"
            )
        )
        with pytest.raises(ApiError) as error:
            api.start_session()
        assert error.value.message == UNREADABLE_REPLY


def test_the_http_client_against_the_real_api_with_a_fake_model(web_factory, tmp_path, owner):
    """Shapes checked end to end: a session, an upload and its job, a question, a delete."""
    state = WebState(web_factory, FakeEmbedder(), tmp_path / "uploads", SECRET, FakeLLM())
    app.dependency_overrides[web_state] = lambda: state
    app.dependency_overrides[current_time] = sessions.utc_now
    try:
        with TestClient(app) as http:
            api = HttpApi(client=http)
            token = api.start_session()
            job_id = api.upload(token, "report.pdf", PDF)
            job = api.job(token, job_id)
            assert (job["status"], job["file_name"], job["pages_done"]) == ("done", "report.pdf", 3)
            reply = api.ask(token, "What did the cooperative count?", "own")
            assert {"answer", "claims", "passages"} <= set(reply)
            with pytest.raises(ApiError) as refused:
                api.ask(token, "Again?", "own")  # within 3 seconds
            assert (refused.value.status, refused.value.message) == (
                429,
                "Please wait a few seconds between questions.",
            )
            assert api.delete(token) == Deleted(True, DELETED)
            busy = api.start_session()
            sessions.start_upload(web_factory, busy.split(".")[0], "slow.pdf")  # in progress
            assert api.delete(busy) == Deleted(False, sessions.DELETE_PENDING)
            with pytest.raises(ApiError) as ended:
                api.job(token, job_id)
            assert (ended.value.status, ended.value.message) == (401, sessions.SESSION_ENDED)
    finally:
        app.dependency_overrides.clear()


# --- settings --------------------------------------------------------------------------------


def test_usage_statistics_are_turned_off() -> None:
    config = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["gatherUsageStats"] is False
