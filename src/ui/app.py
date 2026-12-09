"""The web app's browser UI. Run it with ``uv run streamlit run src/ui/app.py`` while the API runs
(``uv run uvicorn src.api.app:app --host 127.0.0.1``). The API's address is read from
RAG_API_URL, by default http://127.0.0.1:8000.

The UI holds no rules of its own: every limit is the API's, and every refusal is the API's own
plain sentence. The session's token lives only in this browser tab's session state and travels
in the ``X-Session-Token`` header. A session is started at the first action, not when the page
opens, so a visitor who only looks starts none. The visitor's address goes with that first
request, for the API's limit on new sessions from one address.

**Everything from the API and from an uploaded file is shown as plain text only,** with
``st.text``, which renders neither Markdown nor HTML: answers, claims, passage text, file names,
pages and sections, and every message. So no link or image element is ever produced from them.
Markdown is used only for the UI's own fixed headings, and a progress bar's caption holds only
numbers.
"""

import os
from dataclasses import dataclass

import httpx
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")
VISITOR_HEADER = "X-Visitor-Address"  # the API believes it only from this machine
REQUEST_TIMEOUT = 180  # seconds: above the answer model's own 120-second limit
POLL_EVERY = 1  # seconds between progress checks of an upload
ACCEPTED_TYPES = ["pdf", "docx", "txt", "md", "markdown", "html", "htm", "csv"]
SAMPLE_EXAMPLE = "What are the four functions of the AI RMF Core?"

UNREACHABLE = "The service cannot be reached right now. Please try again later."
UNREADABLE_REPLY = "The service gave a reply that could not be read. Please try again later."
DELETED = "Your files and your session were deleted."
NO_QUESTION = "Type a question first."
NO_FILE = "Choose a file first."
ABSTAINED = "The answer says the files do not hold enough to answer this."
CLAIMS_UNREADABLE = "The answer's claims could not be read, so no claim is linked to a passage."
NO_PASSAGE = "This claim names no passage it was given."


class ApiError(Exception):
    """A refusal or failure, with the plain sentence to show. ``status`` is 0 with no reply."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Deleted:
    at_once: bool
    message: str


class HttpApi:
    """The web app's API, over HTTP."""

    def __init__(self, base_url: str = API_URL, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT)

    def _call(
        self, method: str, path: str, token: str | None = None, headers=None, **kwargs
    ) -> dict:
        headers = dict(headers or {})
        if token:
            headers["X-Session-Token"] = token
        try:
            response = self._http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError:
            raise ApiError(0, UNREACHABLE) from None
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ApiError(response.status_code, UNREADABLE_REPLY)
        if response.status_code >= 400:
            detail = body.get("detail")
            raise ApiError(
                response.status_code, detail if isinstance(detail, str) else UNREADABLE_REPLY
            )
        return body

    def start_session(self, address: str | None = None) -> str:
        """``address`` is the visitor's, for the API's limit on new sessions from one address."""
        headers = {VISITOR_HEADER: address} if address else {}
        return str(self._call("POST", "/sessions", headers=headers)["token"])

    def upload(self, token: str, name: str, content: bytes) -> int:
        body = self._call("POST", "/uploads", token, files={"file": (name, content)})
        return int(body["job_id"])

    def job(self, token: str, job_id: int) -> dict:
        return self._call("GET", f"/jobs/{job_id}", token)

    def ask(self, token: str, question: str, source: str) -> dict:
        return self._call(
            "POST", "/questions", token, json={"question": question, "source": source}
        )

    def delete(self, token: str) -> Deleted:
        body = self._call("DELETE", "/session", token)
        if body.get("deleted") is True:
            return Deleted(True, DELETED)
        detail = body.get("detail")
        return Deleted(False, detail if isinstance(detail, str) else DELETED)


# --- state -----------------------------------------------------------------------------------


def state() -> dict:
    """This tab's state. ``api`` is set beforehand by the tests, with a fake."""
    ss = st.session_state
    if "api" not in ss:
        ss.api = HttpApi()
    for key, value in (("token", None), ("job", None), ("files", []), ("answer", None)):
        ss.setdefault(key, value)
    ss.setdefault("messages", [])
    return ss


def say(message: str) -> None:
    """A message for the visitor, shown at the top of the page on this run, as plain text."""
    st.session_state.messages.append(message)


def visitor_address() -> str | None:
    """The visitor's address as Streamlit has it: the connection's own, or, from a proxy on this
    machine, the one the proxy forwards. None for a visitor on this machine itself."""
    return st.context.ip_address


def ensure_session(ss) -> str:
    if ss.token is None:
        ss.token = ss.api.start_session(visitor_address())
    return ss.token


def session_over(ss, error: ApiError) -> None:
    """The session ended (expired, deleted, or refused): forget it, so the next action starts
    a new one."""
    ss.token, ss.job, ss.files, ss.answer = None, None, [], None
    say(error.message)


def act(ss, action) -> None:
    """Run one action against the API, showing any refusal in plain words."""
    try:
        action()
    except ApiError as error:
        if error.status == 401:
            session_over(ss, error)
        else:
            say(error.message)


# --- the page --------------------------------------------------------------------------------


def show_messages(ss) -> None:
    for message in ss.messages:
        with st.container(border=True):
            st.text(message)
    ss.messages = []


def upload_section(ss) -> None:
    st.subheader("Your files")
    chosen = st.file_uploader("Add a file", type=ACCEPTED_TYPES)
    busy = ss.job is not None
    if st.button("Upload", disabled=busy):
        if chosen is None:
            say(NO_FILE)
        else:

            def upload() -> None:
                token = ensure_session(ss)
                ss.job = {"id": ss.api.upload(token, chosen.name, chosen.getvalue())}

            act(ss, upload)
        st.rerun()
    if ss.job is not None:
        progress()
    for name in ss.files:
        st.text(name)


@st.fragment(run_every=POLL_EVERY)
def progress() -> None:
    """The upload's progress, checked every second while it runs."""
    ss = st.session_state
    if ss.job is None or ss.token is None:
        return
    try:
        job = ss.api.job(ss.token, ss.job["id"])
    except ApiError as error:
        if error.status == 401:
            session_over(ss, error)
        else:
            say(error.message)
            ss.job = None
        st.rerun(scope="app")
    done, total = job.get("pages_done") or 0, job.get("pages_total")
    if job.get("status") in ("done", "failed"):
        ss.job = None
        if job["status"] == "done":
            ss.files.append(str(job.get("file_name", "")))
        else:
            say(str(job.get("error") or UNREADABLE_REPLY))
        st.rerun(scope="app")
    if isinstance(total, int) and total > 0:
        st.progress(min(done / total, 1.0), text=f"{min(done, total)} of {total} pages done")
    else:
        st.progress(0.0, text="Reading the file")


def question_section(ss) -> None:
    st.subheader("Ask a question")
    question = st.text_input("Your question")
    mine, sample = st.columns(2)
    if mine.button("Ask about my files"):
        ask(ss, question, "own")
    if sample.button("Try the sample document"):
        ask(ss, question or SAMPLE_EXAMPLE, "sample")
    st.caption(
        "The sample document is NIST AI 100-1, the AI Risk Management Framework. Its button "
        "needs no upload; with no question typed it asks: " + SAMPLE_EXAMPLE
    )


def ask(ss, question: str, source: str) -> None:
    if not question.strip():
        say(NO_QUESTION)
        st.rerun()

    def asking() -> None:
        token = ensure_session(ss)
        ss.answer = {"question": question, "reply": ss.api.ask(token, question, source)}

    act(ss, asking)
    st.rerun()


def answer_section(ss) -> None:
    if ss.answer is None:
        return
    reply = ss.answer["reply"]
    st.subheader("Answer")
    st.text(str(ss.answer["question"]))
    st.text(str(reply.get("answer", "")))
    if reply.get("abstained"):
        st.text(ABSTAINED)
    if reply.get("claims_unreadable"):
        st.text(CLAIMS_UNREADABLE)
    passages = {p.get("number"): p for p in reply.get("passages", [])}
    for claim in reply.get("claims", []):
        with st.container(border=True):
            left, right = st.columns(2)
            left.text(str(claim.get("text", "")))
            passage = passages.get(claim.get("passage"))
            with right:
                if passage is None:
                    st.text(NO_PASSAGE)
                else:
                    show_passage(passage)
    if passages:
        with st.expander("Every passage the answer was given"):
            for passage in passages.values():
                with st.container(border=True):
                    show_passage(passage)


def show_passage(passage: dict) -> None:
    st.text(f"Passage {passage.get('number')}")
    st.text(str(passage.get("file_name", "")))
    if passage.get("location"):
        st.text(str(passage["location"]))
    st.text(str(passage.get("text", "")))


def delete_section(ss) -> None:
    if ss.token is None:
        return
    st.subheader("Delete")
    if st.button("Delete my files"):

        def deleting() -> None:
            deleted = ss.api.delete(ss.token)
            ss.token, ss.job, ss.files, ss.answer = None, None, [], None
            say(deleted.message)

        act(ss, deleting)
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Ask your documents")
    ss = state()
    st.title("Ask your documents")
    st.caption(
        "Upload a file and ask questions about it. Each answer shows the passages it cites. "
        "Files are deleted after 24 hours, or at once with the delete button."
    )
    show_messages(ss)
    upload_section(ss)
    question_section(ss)
    answer_section(ss)
    delete_section(ss)


if __name__ == "__main__":
    main()
