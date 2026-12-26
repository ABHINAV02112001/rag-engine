# The web app

What was decided before it was built, what each part gave, and what changed since. The summary table
of every row is in [`eval/ablation.md`](../ablation.md).

**The first browser screen was built in Streamlit and removed on 2026-12-21,** when the React page in
`web/` replaced it. The sections that describe the Streamlit screen are kept as a record of what was
built and tested then, and say so. [The web app as it stands](#the-web-app-as-it-stands) describes
today's.

## The web app: decisions and fixed settings

Written and committed before any code of the web app. The web app wraps the measured pipeline so
that a visitor can upload a file and ask questions about it without touching code: an API
(upload, job status, ask, delete workspace), ingestion as a background job with progress, anonymous
sessions, quotas, and a browser UI with a "try a sample document" button. Questions, passages,
file names, file text and answers are never printed or logged; every check reports counts only.

### No ablation row

This work adds no row to the ablation table, because it changes no measured component: retrieval,
chunking of the existing formats, the embedding model, the answer model and its settings, prompt
`v2`, the output cleaning and the judge all stay as they are. What stands in place of a row is
the retrieval check of the ask endpoint: the API's search path, run for the row 12 control's 197
stored question vectors, must return **197 of 197 identical chunk ids in the same order**, and a
test pins that the ask endpoint uses the same settings object as the question command
(`PIPELINE_SETTINGS` in `src/ask.py`, imported, not copied).

### Decisions

**A. Keeping each visitor's files apart: the web app gets its own login, which is not a
superuser.**

- A new login role has no superuser rights and no BYPASSRLS. It is a member of `rag_app`, so the
  row-level security policies of migration `0006` bind every query it makes, not only the scoped
  transactions.
- The API connects through its own connection string, `APP_DATABASE_URL`. A code path that forgets
  to set the workspace sees 0 rows, not every visitor's rows. The API cannot see or delete the
  evaluation and red-team workspaces at all.
- **How "at all" is enforced (migration `0007`).** The per-workspace policy alone would let any
  login read a workspace it names, so each of the three tables gets two more policies, both
  restrictive. For a session that logged in as `rag_web`, they allow reading only `web-`
  workspaces, and allow writing or deleting only a session's own workspace (`web-` and 32 hex
  characters), never the sample's. They test `session_user`, which stays `rag_web` even after the
  code switches to `rag_app` and which a login that is not a superuser cannot change. For every
  other login they hold trivially, so the evaluation code and the ingest command are not
  affected.
- The evaluation code, the ingest command and the migrations keep the existing connection
  (`DATABASE_URL`). Nothing measured changes.
- A workspace id is made by the server: `web-` followed by a random 128-bit token. It is never
  taken from a request.
- An uploaded file's name is kept as display text only, never used as a path. The file is saved
  under a generated name.

**B. How a session travels.** The API issues a session token signed with HMAC under a secret
key. The UI keeps it in the browser tab's session state and sends it in a header with each
request. The API checks the signature and the expiry on every request. Reloading the page starts
a new session; the old one is deleted on schedule (D). (Changed with the React page: the token now
survives a reload.)

**C. Limits that stop one visitor running up a bill.**

| Limit | Value |
| --- | --- |
| File size | 20 MB (the readers' existing limit) |
| Pages per PDF | 200 |
| Text per file (every format) | 400,000 tokens |
| Files per session | 5 (a failed upload counts, see F) |
| Pages per session (PDF) | 500 |
| Text per session (every format) | 1,000,000 tokens |
| Questions per session | 30 |
| Question rate | one question every 3 seconds per session |
| Upload jobs at a time | one per session |
| New sessions | 5 an hour from one network address |

PDF is the only format with real pages, so the page limits apply to PDFs; the token limits apply
to every format and are counted from the chunks before anything is embedded. A file over a limit
is refused before any paid call.

**A session's worst case.** Embedding: 1,000,000 tokens x $0.02 per million = $0.02. Questions:
the answer model's input is at most about 8,500 tokens (ten passages of up to 800 tokens, the
prompt and the question) x $1.00 per million = $0.0085, and its output is capped at 600 tokens
(`MAX_ANSWER_TOKENS`) x $5.00 per million = $0.003, so at most $0.0115 a question, and 30 x
$0.0115 = $0.345. In all, about $0.37.

**The two global caps:**

| Cap | Value | After it is reached |
| --- | --- | --- |
| Daily | $1.00 a day (UTC), all sessions together | uploads and questions are refused until the next day |
| Total | $15.00 across all time | uploads and questions are refused until the owner resets it by hand |

**How the caps are checked.** Before every paid call, not after it, as the evaluation code does:

1. The call's worst case is computed. An embedding request: its tokens, counted before it is
   sent, x $0.02 per million. An answer: the prompt's tokens, counted before it is sent, x $1.00
   per million, plus 600 output tokens x $5.00 per million.
2. In one database transaction, with the spend row locked so that two calls cannot both pass, the
   call goes ahead only if the day's spend plus all open reservations plus this worst case stays
   within $1.00, and the total does the same within $15.00. The worst case is then recorded as a
   reservation.
3. After the call, the reservation is replaced by the cost of the tokens the reply reports. If
   the call fails or times out, the reservation is kept as spent, because a failed call may
   still have been billed.

**Reservations that are never settled.** If the process stops between a call and its settlement,
the reservation stays open. It is then settled as spent: when the API starts, for every
reservation still open, and in the sweep, for any reservation older than the call's time limit
(120 seconds) plus a margin of 5 minutes. Counting it as spent is the safe direction, because a
call that was sent may have been billed. It means that a crash can over-count the day's spend;
over-counting is preferred to a reservation that holds part of the cap for ever.

The session limits are checked the same way, before the call. The total is reset by a command
that the owner runs by hand; the reset is recorded with its time, and the spend before it is
kept.

**The network address** behind the new-session limit is never stored as it is: only a salted hash,
kept for one hour. The API listens on the local machine only. (The Streamlit screen passed the
visitor's address to it. The API now counts the connection's own address.)

**D. Retention.** A workspace is deleted 24 hours after it was created. The delete button deletes
it at once. A sweep runs when the API starts and every 10 minutes. For each expired session it
deletes the workspace's documents, chunks and embedding-cache rows, then the session's job and
session rows. The sweep and the delete button share one delete, which refuses any workspace
whose id does not start with `web-`, and refuses the sample's workspace. The raw uploaded file is
not kept: it is deleted when its job ends, whether the job succeeded or failed. A delete asked
for while an upload is in progress is recorded and finished by the sweep (below, "A delete while
an upload is in progress").

**E. CSV: read as plain table text.** A CSV file goes through the existing pipeline like any other
text:

- It is decoded as the plain-text reader decodes text, and parsed with Python's own `csv` module.
  No new dependency is added.
- Each row becomes one line of text, with the cells separated by ` | `.
- It is cut into chunks of whole rows, up to the usual chunk size, with the header line repeated
  at the top of each chunk.
- It is cited by file name and row range (for example `sales.csv, rows 2-41`), stored in the
  existing section field, so no column is added. The rule on `documents.source_format` does
  have to accept `csv`: that is migration `0008`, which changes only that rule.
- Invisible characters are stripped, as for every format.

**The limit, stated plainly:** questions that need totalling, counting or comparing across many
rows will not work, because the file is read as text rather than queried. The model sees at most
ten chunks of rows.

**Considered and not built: a validated, read-only SQL path for CSV files.** A model would write
SQL that runs on the server against the file. It is not built because it means running
model-written SQL on the server, which this project does not do.

**F. A file that fails to read.**

- The job ends as "failed" with the readers' existing plain reason: unsupported type, too large,
  scanned PDF, no extractable text, or characters that cannot be stored.
- Nothing is stored, and the file is deleted.
- The failure counts as one of the session's 5 files, so failures cannot be used to probe without
  limit. It uses none of the page or token quota, and no embedding is paid.

**G. The sample document.** NIST AI 100-1, *Artificial Intelligence Risk Management Framework (AI
RMF 1.0)*, 48 pages, which is not subject to copyright in the United States (see
`eval/sources.md`).

- It is stored once in its own workspace, `web-sample`. Sessions may ask it questions but never
  write to it or delete it, and the sweep never touches it.
- It is ingested from the copy in `data/`; the file is not committed.
- The evaluation workspace `eval-golden`, which holds the same document, is not used and not
  changed.

**H. Where the code lives.** The API in `src/api/`. The first UI was in `src/ui/app.py`, since
removed; the React page is in `web/`.

**I. Progress page by page, stored all at once.** The job embeds in batches of about 10 pages and
records the pages done after each batch, so the UI can show progress. The document is stored in
one transaction at the end, as the ingest command does, and becomes searchable only then. A job
that fails partway leaves nothing stored. Vectors already paid for are kept in the embedding
cache, so uploading the same file again does not pay twice for them.

### When the model fails or times out

- **The visitor sees a plain message,** never a stack trace or an internal error: "The answer
  could not be produced this time. Nothing was retried. You can ask again; it counts as a new
  question." An embedding failure during an upload ends the job as "failed" with a plain message
  of the same kind. Details go to the server log as an error type and a count only, never with
  the question or the file's text.
- **The web app makes no automatic retries: 0, for the answer model and for embeddings.** The
  reason is cost: a call that failed or timed out may still have been billed, so a retry can pay
  twice for one question without the visitor knowing, and every automatic retry would also have
  to pass the caps again. This is the rule the evaluation runs already follow ("each call sent
  once, no retry"). The answer model is created with `max_retries=0`, as the evaluation runs
  create it, and keeps its existing 120-second limit. The embedder used by the web app is created
  with no retries; the ingest command's embedder keeps its retries.
- **Asking again is the visitor's choice.** It counts as a new question against the session's 30
  and is checked against both global caps like any other.

### What a visitor's answer looks like: the three display requirements

| Requirement | Where it lands |
| --- | --- |
| An answer's links are shown as plain text, never as clickable links | The API returns the answer, claims, passages and file names as plain strings and builds no HTML or Markdown. The UI shows them only as plain text, never through Markdown or HTML rendering. Passages and file names come from uploaded files, so they are untrusted too and are shown the same way. Tests at the API and in the UI. |
| Nothing in an answer is ever loaded automatically, images included | The output cleaning already removes every image. Because the UI shows text only, no image or link is ever fetched. A UI test gives an answer and a passage that hold a Markdown image and an HTML `<img>`, and checks that no image or link element is produced. |
| Each cited passage is shown with its own pages, not the page the model gave | The API maps each claim to its passage by `chunk_id` and returns that passage's own pages or section, as the question command does. The model's page is not sent to the UI. A test with a fake model that gives a wrong page checks that the wrong page never appears. |

### The sample document: one source a question

- **A question names its source:** the session's own files, which is the default, or the sample
  (`"source": "own"` or `"sample"`). Never both in one question, so a sample passage can never
  appear in an answer about the visitor's own file.
- **No other workspace can be named.** Any other value of the source is refused in plain words,
  without being counted. A workspace named anywhere else in the request is ignored, as before.
- **The sample is read-only to every session.** A session can never write to it or delete it,
  and the existing refusals stay: the web login's policies, and the delete that refuses
  anything but a session's own workspace.
- **A sample question counts like any other:** against the session's 30 questions and its
  rate of one every 3 seconds, and against both spend caps. Its spend is charged in the ledger
  to the asking session, never to the sample.

### Two approximations, chosen and not forgotten

- **Questions are capped at 1,000 characters.** This was not among the fixed settings; it keeps
  a question within the per-question worst case fixed above. A longer question is refused in
  plain words and not counted.
- **The prompt's tokens are counted with the embedding tokenizer, plus 10% and 64 tokens.** The
  answer model's own tokenizer is not on this machine, and fetching it is a download. For
  English text the embedding tokenizer counts at least as many tokens as the newer one, so the
  reservation errs high. Each answer is settled afterwards to the cost the reply reports, so the
  approximation moves only how much of the cap a call holds while it runs, never what is
  recorded as spent.

### A delete while an upload is in progress

The delete button is never refused because a file is still being processed. Deleting at once
would let the running job store its file afterwards, under a session that no longer exists,
where no sweep would find it. So:

- **The session is recorded as asked to be deleted** by ending it at once: its end time is set
  to the moment of the request. No new column is needed: an ended session is exactly what the
  token check, the quota checks and the sweep already look for.
- **Its token stops working at once.** The session accepts no new upload, no question (on its
  own files or the sample) and no second delete. The quota checks also read the session's end
  time under its row lock, so a request whose token was checked just before the delete cannot
  slip in after it.
- **The visitor is told plainly:** "A file is still being processed. Your session has ended
  now, and your files will be removed once that upload finishes: at most ten minutes after it."
  The ten minutes are the sweep's interval.
- **The upload already running is left to finish.** Its rows are stored and then deleted with
  the rest by the sweep's first round after the job has ended, so no row is left without its
  session. Its spend stays in the ledger.

### The visitor's address, for the limit on new sessions

**This section describes the Streamlit screen, removed on 2026-12-21.** The header below went with it.

Streamlit called the API from its own server, so every request reached the API from that server's
address, the same for every visitor. Counted that way, the limit of 5 new sessions an hour from one
address would have counted all visitors together.

- **The UI passed the visitor's address** in an `X-Visitor-Address` header on the request that
  started a session. It took it from Streamlit (`st.context.ip_address`). Streamlit ran on uvicorn,
  which takes the address from the connection itself and believes a proxy's forwarded-address header
  only when that connection comes from this machine (its default,
  `FORWARDED_ALLOW_IPS=127.0.0.1,::1`). So the address was the visitor's own when the visitor
  connected directly, or through a proxy on this machine. Streamlit gave no address for a visitor on
  this machine itself; the UI then sent none.
- **The API believed the header only from a loopback connection,** where the UI ran. From any other
  connection it was ignored and the connection's own address was counted, so nobody reaching the API
  directly could choose the address. A value that was not an IP address was ignored too. The address
  was kept only as a keyed hash, for an hour, as it still is.
- **Behind a proxy on another machine** Streamlit saw the proxy's address, not the visitor's. That
  case was left open. The API now handles it: no session starts behind a proxy until
  `FORWARDED_ALLOW_IPS` names it (see [The web app as it stands](#the-web-app-as-it-stands)).

### Secrets

No secret is ever committed. The web app's database password and the session-signing secret live
in `.env` only, beside the existing ones. `.env.example` gains the setting names with empty values.
No migration holds a password: migration `0007` creates the login role without one, and the
password is set from `.env` by a one-time setup command. LangSmith tracing is never switched on by
the web app.

**Nothing is sent by the libraries either.**

- Streamlit sends usage statistics to its developers by default. While it was used, the project turned
  this off in its own configuration (`browser.gatherUsageStats = false`, in `.streamlit/config.toml`),
  and a test checked it. Streamlit and that file are gone.
- `opentelemetry-api` arrived as a dependency of Streamlit. It is an interface only, with no
  exporter, so nothing was sent by it.

### Files this work added

The list is the first design's. `src/ui/app.py`, `.streamlit/config.toml` and `tests/test_ui.py` were
removed with the Streamlit screen; the React page is in `web/`.

- `src/api/app.py`: the endpoints (upload, job status, ask, delete workspace).
- `src/api/sessions.py`: the signed sessions, quotas, the global caps and their manual reset, and
  the retention sweep.
- `src/api/jobs.py`: the upload job (real-type checks, limits, reading, batched embedding with
  progress, storing).
- `src/ui/app.py`: the browser UI.
- `.streamlit/config.toml`: the UI's settings, with usage statistics turned off.
- `migrations/versions/0007_web_app.py`: the session, job and spend tables, and the web app's login
  role.
- `tests/test_api.py`, `tests/test_api_jobs.py`, `tests/test_ui.py`, and the shared web
  fixtures in `tests/conftest.py` (the web app's login on a throwaway database, and the OpenAI
  address pointed at a closed local port).

**Files this work changed:**

- `src/ingestion/formats.py`: the CSV reader, and `.csv` accepted by `reader_for`.
- `src/ingestion/chunking.py`: cutting by whole rows with the header repeated.
- `src/ingestion/embedder.py`: the number of retries becomes a setting; the default stays as it
  is.
- `src/common/models.py`: the three new tables, so the models and the migrations still describe
  the same tables.
- `src/common/config.py` and `src/common/db.py`: the setting `APP_DATABASE_URL` and the one-time
  command `uv run python -m src.common.db set-web-password`, which sends the password to the
  database only as its SCRAM hash, made on this machine.
- The existing reader and chunking tests, for CSV.

**The chunking guard.** `src/ingestion/chunking.py` is a measured component, so adding the CSV
row-chunking must change nothing for any existing format. The same holds for the reader change in
`src/ingestion/formats.py` and the retry setting in `src/ingestion/embedder.py`, whose default
does not change. The check, free (no embedding, no model):

- The 87 evaluation filings are read and chunked again with the changed code, and every chunk is
  compared with the chunks stored for them: same count, and every chunk byte-identical, in
  order, with the same pages.
- **The reference is the scanned copies, `eval-golden-scanned` and `eval-financebench-scanned`
  (14,224 chunks),** which today's readers made with the ingestion scan on. The original
  workspaces `eval-golden` and `eval-financebench` (14,269 chunks) were chunked before the scan
  existed, so today's code does not reproduce them, by design.
- **The same comparison is run first on the unchanged code,** before any edit, so that a
  difference can be told apart from one the CSV change would cause.
- **If a single chunk differs, at either run, the work stops for a decision** rather than being
  worked around.
- The embedder used by the ingest command is checked to keep its retries, by a test.
- `pyproject.toml` and `uv.lock`: `fastapi`, `uvicorn`, `python-multipart` and `streamlit`. No
  package already in use may change version; if one would, the work stops for a decision.
  `httpx` is declared too, at the version already locked (0.29.0): it was already present
  through another package (`langchain-core`), and is now declared because the UI uses it
  directly to call the API. No package changed version.
- `.env.example`, `README.md` and these notes.

**Not touched:** the measured pipeline (`src/agent/graph.py`, `PIPELINE_SETTINGS`, retrieval),
every prompt (`v1`, `v2`, `f1`, `f2`, `v3`, `c-scan-1`), the judge and its lock files, the stored
evaluation and red-team workspaces and their caches, the evaluation code, migrations `0001` to
`0006`, the ingest command's behaviour and `src/ask.py`.

### Paid calls

Only two, each with a dry run first and its own cap:

| Run | Arithmetic | Expected | Cap |
| --- | --- | --- | --- |
| The sample document | 48 pages x about 933 tokens a page = about 44,800 tokens x $0.02 per million | $0.0009 | $0.01 |
| The end-to-end run: one small file per format (six: PDF, DOCX, TXT, Markdown, HTML, CSV), one question each, three questions on the sample, then the workspace deleted | embedding about 12 pages x 933 = about 11,200 tokens, $0.0002; 9 questions x $0.0115 at most = $0.104 | about $0.10 | $0.15 |

The 933 tokens a page is the evaluation filings' average (11,346,400 tokens over 12,155 pages).
Every other check is free. Tests use the fake model and the fake embedder, with the OpenAI address
pointed at a closed local port so that nothing can leave the machine by mistake.

### The end-to-end run: checks by eye in a browser

Done by the owner, in a browser, during the end-to-end run. For each of an answer, a passage
and a file name (the file uploaded under a name that holds them), each holding a bare URL
(`https://example.com/x`), a Markdown link (`[text](https://example.com/y)`) and an HTML image
(`<img src="https://example.com/z.png">`):

- all three appear as plain text, character for character;
- nothing on the page is clickable: no link is made from any of them;
- no image is drawn, and the browser's network panel shows no request to `example.com`.

A file name cannot hold `/`, which the upload removes, so the file name's URL and link are
checked as far as that allows; the HTML image needs none.

### Stop points

1. After these settings are committed.
2. After the dependencies are added and the lock file is checked.
3. After the database dump and migration `0007`, with the stored rows fingerprinted before and
   after.
4. After the chunking guard is run on the unchanged code (the 87 filings against the stored
   scanned chunks).
5. After the upload job and the CSV reader, with free tests and the chunking guard run again on
   the changed code.
6. After sessions, quotas, the global caps and the sweep, with free tests.
7. After the ask endpoint and its retrieval check (197 of 197).
8. After the delete endpoint, with free tests.
9. After the UI, with free tests.
10. After the sample document's dry run, then after its ingest.
11. After the end-to-end run's dry run, then after the run.
12. After the notes and the README are written.

Nothing is committed, pushed or tagged without the owner's approval at the stop point.

### The upload endpoint and the upload job: result (free)

`src/api/jobs.py` and `src/api/app.py`, built as fixed above, without CSV (which comes with its
own migration) and without sessions or quotas (the API refuses every request until sessions are
built). No model or embedding call was made and nothing was spent.

- **Endpoints:** `POST /uploads` saves the file and starts its job in the background;
  `GET /jobs/{job_id}` gives the job's status, pages done, pages in all, and the plain reason if
  it failed, to its own session only. The API publishes no documentation pages.
- **Before the body is read,** a request that declares more than the file limit plus 64 KB is
  refused. A request that declares no length is still cut off at 20 MB while it is saved. On a
  public server, a size cap in front of the API is still needed, because the request is received
  before the API sees it.
- **Under the web app's login:** the job's every statement runs as `rag_web`. A job pointed at a
  workspace that is not a session's stores nothing.
- **Tests:** 51, all free. They cover:
  - one tiny file per format (PDF, Word, text, Markdown, HTML), each stored in its workspace with
    its temporary copy gone;
  - refusals, each storing nothing, embedding nothing and leaving no file: content that disagrees
    with the name (7 pairs), a picture, a program and a zip renamed, types not accepted, empty,
    over 20 MB, over 200 pages (refused before the text is read), over 400,000 tokens, scanned,
    no text, a damaged PDF, and a second file with the same name;
  - progress: on a 25-page PDF, the pages done seen by each request are 0, 10 and 20, and the
    job ends at 25 of 25;
  - a failure on the second request: nothing stored, the first batch's paid vectors kept in the
    cache, the failed request not sent again, the plain message shown, the file gone;
  - nothing from a file reaches the logs: a made-up word in the file and one in its name never
    appear in the log, the console or a job's error, including when an error's own message holds
    both.
- **Breaks:** 15 of 15 turned a test red, each file restored: the real type not checked, any zip
  taken for a Word file, the page limit off, the token limit off, the file saved under the
  visitor's name, the size limit off, the temporary file kept, progress not recorded, an
  embedding error shown raw, a failure logged with its message, the same name stored twice,
  control characters kept in names, the web embedder retrying, a server error showing its
  message, and the documentation pages on.

### Sessions, quotas, the global caps and the sweep: result (free)

`src/api/sessions.py`, wired into the upload job and the API, built as fixed above. No model or
embedding call was made and nothing was spent.

- **Sessions.** `POST /sessions` makes the workspace id itself (`web-` and 32 random hex
  characters) and returns a token: the workspace, its expiry and an HMAC-SHA-256 signature
  under `SESSION_SECRET` (at least 32 characters, in .env only). Every request sends it in
  the `X-Session-Token` header. The signature, the token's expiry and the session's row (it
  must still exist and be unexpired) are checked each time. A workspace named anywhere else in a
  request (query, form, another header) is ignored. The network address is kept only as a keyed
  hash, cleared by the sweep after an hour. Taking the address from the connection is right only
  when nothing sits in front of the API; behind a proxy it must come from the proxy's header,
  which was left open at this step (it is now settled: see "The web app as it stands").
- **Quotas,** each checked with the session's row locked, before anything is spent, refused in
  plain words: 5 files (a file counts once its job is created, even if it later fails), 500 PDF
  pages and 1,000,000 tokens (counted before embedding, given back if the file is not stored),
  30 questions and one every 3 seconds (counted by a function the question endpoint will call),
  one upload job at a time, and 5 new sessions an hour from one address. The per-file limits
  are the upload job's.
- **The caps.** Before each embedding request, with the ledger locked, the worst case is
  reserved only if today's settled spend plus every open reservation plus the worst case stays
  within $1.00, and the spend since the last reset plus every open reservation plus the worst
  case stays within $15.00. Amounts are rounded up to a millionth of a dollar. A refused
  request is never sent. After it, the reservation becomes the cost the reply reports; a failed
  request keeps its worst case as spent. The lock is a table lock on the ledger, which holds
  for the whole check-and-write.
- **The reset command.** `uv run python -m src.api.sessions reset-total`, run by hand as the
  database owner. It writes a row with its time, deletes nothing, and prints the total counted
  before it.
- **At start-up** every open reservation is settled as spent, and every job still queued or
  running is marked failed with a plain reason, so it no longer holds the one upload slot. A
  file a stopped job had counted against the session stays counted; this errs on the safe side.
  Then the sweep runs. It runs again every 10 minutes: stale reservations (older than 120 s plus
  5 minutes) settled as spent, addresses older than an hour forgotten, then each expired
  session's documents, chunks and cache rows deleted, and after them its job and session rows.
  It deletes only a workspace matching `web-` and 32 hex characters, never `web-sample`. The
  ledger keeps its rows.
- **Tests:** 46 more, all free, with a fake clock where time matters. They cover:
  - each quota one under, at and one over its edge, spending nothing;
  - session expiry and the address window to the second;
  - both caps refusing before the call, including a call whose worst case alone crosses the
    cap;
  - two reservations, and two uploads, arriving at once that only one can fit: exactly one
    passes;
  - a stale reservation settled by the sweep while a recent one is left, and all of them at
    start-up;
  - a failed request keeping its reservation as spent;
  - the reset keeping the earlier spend;
  - the sweep refusing non-session workspaces and the sample, deleting only the expired session
    and leaving the evaluation, red-team and sample rows and the ledger as they were;
  - tampered, foreign-secret and expired tokens refused, and a workspace named in a request
    ignored.
- **Breaks:** 34 of 34 turned a test red, each file restored. Among them: the ledger lock
  removed, the cap checked after the call instead of before, the session row lock removed, the
  worst case or open reservations left out, a failed call's reservation released, the reply's
  cost ignored, the token's signature or expiry not checked, the workspace taken from a
  request header, the address stored as is, each quota moved one past its edge, the sweep
  deleting unexpired sessions, the ledger or a non-session workspace, and a short secret
  accepted. The token-expiry break was first missed, because the session row expires at the
  same moment; a test with a token that expires before its session now catches it.

### The ask endpoint: result (free)

`POST /questions` in `src/api/app.py`. No model or embedding call was made and nothing was spent.

- **The measured pipeline, imported.** The endpoint builds `GraphPipeline` with
  `PIPELINE_SETTINGS` imported from `src/ask.py`; a test pins that it is the same object, and
  another records the settings the endpoint actually builds with. Neither `src/ask.py` nor the
  pipeline changed.
- **The session's own workspace only,** through the web app's login. A session with no stored
  file is refused before anything is counted or spent.
- **What comes back, all plain strings,** with no HTML or Markdown built and nothing escaped:
  the answer, each claim with the number of the passage it cites, and each passage with its
  number, file name, location and text. A claim is matched to its passage by chunk id; the
  location is the passage's own pages (PDF) or the headings above it. The page and source
  number the model wrote are not sent.
- **Question limits:** 30 a session and one every 3 seconds, checked before anything is spent.
  An empty question, or one over 1,000 characters, is refused without being counted. The
  1,000-character cap is an addition: it keeps the question within the worst case fixed above.
- **The caps,** before each call: the question's embedding (its tokens, counted exactly), then
  the answer, reserved at its worst case: the prompt's tokens at the model's input price plus
  600 output tokens. The answer model's own tokenizer is not on this machine and fetching it is
  a download, so the prompt is counted with the embedding tokenizer, plus 10% and 64 tokens for
  the messages' framing and the reply's schema. For English text this tokenizer counts at least
  as many tokens as the newer one, so the reservation errs high. The reservation is then
  replaced by the cost the reply reports. A model whose price is not known is refused, since it
  cannot be capped.
- **Errors.** The answer model is made with no retries and its 120-second limit. An error or
  a timeout gives the fixed plain message (502). The call is not sent again, and its reservation
  is kept as spent. A local stand-in server counted exactly one request for a server error and
  for a timeout, through the real client.
- **The retrieval check, free:** the API's own search path (`build_pipeline`, its embed and
  retrieve steps, `PIPELINE_SETTINGS`), with the 197 stored question vectors of the row 12
  control, returned **197 of 197 identical chunk ids in the same order**, both against today's
  plain search and against the reference taken before migration 0007. The web login cannot read
  the evaluation workspaces, by design, so the check ran through the owner's connection, which
  scopes itself to each workspace the same way. Nothing was embedded, and nothing was written to
  the spend ledger.
- **Tests:** 17 more, all free. They cover:
  - the settings object pinned;
  - a wrong page from the model that appears nowhere in the response;
  - an answer, a passage and a file name holding a Markdown link, a bare URL, an HTML image,
    a tag and an ampersand, all returned exactly as plain text;
  - the question limits at their edges;
  - the caps refusing before the question is embedded, and before the answer call on its
    worst case;
  - a model error and a timeout, each giving the plain message, sent once, with the
    reservation kept;
  - another session's files never reaching a session;
  - no question, answer, passage or file name in the logs.
- **Breaks:** 15 of 15 turned a test red, each file restored: the settings copied instead of
  imported, the model's page sent, a claim mapped by the model's number, the answer escaped as
  HTML, the question limits not applied, the answer or the question's embedding not capped, the
  answer's cap checked after the call, a failed answer's reservation released, the worst case
  ignoring the prompt, the answer settled to its worst case, a raw error shown, the question
  logged on failure, the answer model retrying, and the empty-session check off. The escaping
  break was first missed, because the test answer had nothing escaping would change; an `&`
  and a tag were added.

### The sample rule and the delete endpoint: result (free)

No model or embedding call was made and nothing was spent.

- **The sample rule,** as fixed above, built into `POST /questions`.
- **`DELETE /session`** deletes the session's own workspace and its rows at once, with the
  sweep's own delete. The workspace comes from the token only. The sample, and any workspace
  that is not a session's own, are refused by that delete. The spend ledger is kept, and the
  token stops working.
- **The shared delete was tightened.** It was two transactions; a failure between them could
  have left a session row without its files, or files without their session. It is now one
  transaction with the session's row locked: the documents, chunks and cache rows first, then
  the job and session rows. The sweep's delete waits while an upload is queued or running,
  because the job would store its file after the delete and leave rows that no sweep finds;
  the sweep skips such a session and deletes it at a later round. Deleting a session that is
  already gone does nothing.
- **A delete during an upload** is not refused: the session is ended at once and the sweep
  deletes it once the job has finished (above, "A delete while an upload is in progress").
  The endpoint answers 202 with that plain message. Tests: a delete during an upload, then the
  sweep removing the session only after the job has stored its file, with the job's rows gone
  and no row of a web session left without its session; an ended session refusing uploads,
  questions on either source, job status and a second delete; an upload or question already
  past the token check refused under the row lock, at the API too; an immediate delete with no
  upload; any other workspace refused. Breaks: 8 of 8 turned a test red (the running upload
  ignored, the session not ended, the row lock ignoring the end time, the endpoint reporting a
  pending delete as done, the upload endpoint or the question check dropping the time, the end
  time moved later, the ended-session handler removed). One was first missed: the upload
  endpoint dropping the time, since no test let a request pass the token check just before a
  delete; one was added, with a plain 401 for a session that ends between the two checks.
- **Tests:** 26 more, all free. They cover:
  - the own files by default and the sample on request, each alone, and the sample asked
    before any upload;
  - a missing sample refused without counting;
  - ten other sources refused, counting and spending nothing, and workspaces named elsewhere in
    a request ignored;
  - a sample question counting against the 30, the rate and the caps, and charged to the
    asking session;
  - the sample staying read-only to the web login;
  - deleting one session removing only its own rows, with the evaluation, red-team, sample and
    other session's counts and the ledger unchanged;
  - a deleted session's token refused everywhere;
  - deleting twice harmless;
  - a session with an upload in progress left until the upload ends, and the sweep still
    deleting the other expired sessions, oldest first;
  - an upload sent while a delete runs waiting, then being refused, so no job slips in.
- **Breaks, this step:** 15 of 15 turned a test red, each file restored: the delete's row lock
  removed, the quota row lock removed, any source searched by its name, the source not checked,
  the sample searched by default, the own files searched for the sample, a sample question
  charged to the sample or counted against nobody, the delete endpoint doing nothing, an
  upload in progress ignored, a second delete raising, the session row or the documents and
  chunks left behind, the sweep stopping at a busy session, and the sample allowed. Two were
  first missed. The sweep's had no test with more than one expired session; one was added. The
  other removed only the chunks' own delete, which changes nothing, because chunks are deleted
  with their document (`ON DELETE CASCADE`); it was replaced by one that leaves both.
- **The 34 breaks of the sessions step, re-run** because `sessions.py` changed: 33 turned a test
  red. The 34th, the quota row lock, could not be applied, because its line now also appears in
  the delete; it was aimed at the quota lock alone and is caught. The sweep's break was aimed
  again after the sweep's query was reordered, and is caught.

### The UI: result (free)

**This section describes the Streamlit screen, removed on 2026-12-21,** with its tests and settings.

No model or embedding call was made, no server was started, and nothing was spent.

- **`src/ui/app.py`** ran beside the API (address in `RAG_API_URL`, by default
  `http://127.0.0.1:8000`). It held no rules of its own: every limit and every refusal was the API's,
  shown in the API's own words. What a visitor could do:
  - Upload a file, with a progress bar checked every second while the job runs ("3 of 10 pages
    done"), and the plain reason if the file was refused or its job failed. One upload at a time.
  - Ask a question about the session's own files, or press "Try the sample document", which
    needed no upload and asked the typed question, or a fixed example if none was typed.
  - Each claim was shown beside the passage it cited: the passage's number, its file name, its
    own pages or section, and its text. A claim that named no passage said so. Every passage the
    answer was given was listed below.
  - "Delete my files" deleted the session, or, during an upload, showed the API's message that
    the files would be removed once the upload finished.
  - A session started at the first action, not when the page opened. When the API said a session
    had ended, the UI forgot it and the next action started a new one.
- **Plain text only.** Everything from the API or from an uploaded file was shown with `st.text`,
  which renders neither Markdown nor HTML: answers, claims, passage text, file names, pages and
  sections, and every message. Markdown was used only for the UI's own fixed headings and
  captions; a progress caption held only numbers.
- **`.streamlit/config.toml`** turned usage statistics off (`browser.gatherUsageStats = false`).
- **Tests: 26, all free,** in `tests/test_ui.py`, with Streamlit's headless runner and a fake API:
  - an answer, a claim, a passage, a file name, a location, a question, an uploaded file's name
    and a refusal, each holding a Markdown link, a bare URL, a Markdown image, an HTML image
    and tags, all shown unchanged as text, with no image, HTML or link element anywhere and no
    element that renders Markdown holding any of it;
  - a guard on the code: no Markdown, HTML, image, link or alert call anywhere in the UI;
  - progress rising (0, 30, 70 percent) during an upload, the upload button disabled meanwhile,
    and the file listed once done; a job's own refusal shown;
  - each quota, rate, cap and type message shown plainly (ten of them);
  - the sample button asking the sample with no upload; the other button asking the own files;
    an empty question not sent; a model error showing the plain message;
  - the delete button deleting and forgetting the session; the delete-during-upload message;
    an ended session forgotten, with the next action starting a new one; no session at page
    open;
  - the HTTP client turning an unreachable API, an HTML error page and an unreadable refusal
    into plain sentences, and run against the real API app (fake model and embedder, a
    throwaway database): a session, an upload and its job, a question, the 3-second refusal,
    the delete and the token refused after it;
  - the usage statistics setting.
- **The visitor's address** for the limit on new sessions was at first not passed, so every
  visitor would have shared one count. It was passed from the next step on (above, "The visitor's
  address, for the limit on new sessions").
- **What the runner could not see:** it checked the page's elements, not what a browser draws. That
  `st.text` shows a URL without making it a link was checked by eye in the end-to-end run.
- **Breaks:** 28 of 28 turned a test red with the code guard left out, each file restored: the
  answer, a claim, a passage's text, its file name, its location or an uploaded file's name
  rendered as Markdown; the answer as HTML; messages shown as alerts; a file name in the
  expander's label or in the progress caption; progress stuck at zero or not checked again; a
  second upload allowed during one; a finished file not listed; a job's reason dropped; either
  ask button sending the wrong source; the sample button needing a typed question; refusals
  swallowed; an ended session kept; the delete keeping the token or doing nothing; a session
  started when the page opens; an empty question sent; a claim shown without its passage; the
  pending delete's message replaced; a server's HTML error page shown; usage statistics on.
  Two were first missed. The file name in the progress caption: the test's upload ended at its
  first check and the page was checked only at the end; it now runs for two checks and the page
  is checked after every step. The pending delete's message: only the fake API was used; the
  test against the real API now deletes a session during an upload too.

### The visitor's address and the httpx declaration: result (free)

**The address header described here was removed with the Streamlit screen.**

- **Built as fixed above.** The UI sent the visitor's address with the request that started a
  session; the API believed it only from a loopback connection (IPv4 or IPv6) and only if it was
  an IP address.
- **Tests: 9, all free.** From the local UI, from `127.0.0.1` and from `::1`: five sessions for
  one reported address and the sixth refused, another reported address counted on its own, and
  the reported address hashed, not the UI's. From any other connection, six sessions each
  reporting a different address: the sixth refused, and only the connection's own address
  hashed. Four values that are not one IP address ignored. In the UI: the address sent with the
  first request, and the HTTP client sending the header only when there is an address.
- **Breaks: 7 of 7 turned a test red,** each file restored: the header believed from any
  connection, never believed, or taken unchecked; only IPv4 loopback believed; the UI sending no
  address; the HTTP client dropping the header or sending an empty one.
- **`httpx` declared** in `pyproject.toml` at `>=0.29.0`, the locked version. The lock file
  gained only the declaration (two lines); no package changed version.

### The sample document: result (paid, $0.000495)

- **How it is stored.** `uv run python -m src.api.jobs ingest-sample`, run by hand as the
  database owner (the web app's own login cannot write the sample, by design). It takes the
  upload job's own steps: the real-type and page checks, `prepare_document` with the ingestion
  scan, and embedding through `capped_embed`, so the request was reserved against both global
  caps first and recorded in the spend ledger under `web-sample`. The embedder makes no
  retries. A dry run reads and counts only; a real run needs `--yes`, is refused before any
  request if the worst case is over its cap ($0.01 by default), and is refused if the sample is
  already stored, so it is never paid for twice.
- **Dry run (free):** 48 pages, 31 chunks, 24,721 tokens, worst case $0.000495, cap $0.01. The
  plan's estimate, 44,800 tokens and $0.0009, used the filings' 933 tokens a page; this
  document's pages hold less text.
- **Real run:** 1 document and 31 chunks stored, as the dry run counted, all from
  `text-embedding-3-small`; 31 embedding-cache rows. **Spent $0.000495 against the $0.01 cap**,
  in one ledger row, reserved at $0.000495 and settled to the same. Both global caps saw it:
  today's total and the total since the last reset each went from $0.000000 to $0.000495.
- **The same chunks as the evaluation's copy:** all 31 match `eval-golden-scanned`'s chunks of
  the same PDF in text and pages, and their vectors lie within 0.001 cosine distance.
- **Nothing else changed:** the rows of every other workspace hash the same before and after
  (documents 1,233, chunks 67,111, embedding cache 44,292).
- **Three free retrieval checks,** through the API's own pipeline (`PIPELINE_SETTINGS`, top 10)
  and the web app's own login, with the golden set's stored question vectors (nothing
  embedded, no model called, nothing written to the ledger), the first, middle and last of the
  13 golden questions on this document that have pages: `nist-01` (gold page 3) found at rank
  5; `nist-07` (page 35) at rank 1; `nist-13` (page 26) at rank 2. All ten hits each time came
  from the sample's one file.
- **Tests: 7, all free,** in `tests/test_api_jobs.py`, with a fake embedder: the dry run
  storing, embedding and recording nothing; the real run storing what the dry run counted, its
  spend settled in the ledger and seen by both caps; a second run refused before any request;
  the per-run cap and a full global cap each refusing before any request; the web login able
  to read the sample but not to store it; a real run refused without `--yes`, before any
  database connection.
- **Breaks: 6 of 6 turned a test red:** the per-run cap not checked, the already-stored check
  removed, the embedding neither capped nor recorded, a dry run going on to embed, the spend
  reported from the worst case, a real run allowed without `--yes`. The last first reached the
  real database through the test (it spent nothing: the sample was already stored, and the
  model's address was a closed port); the test now refuses any database connection.

### The chunking guard and CSV: result (free)

No model or embedding call was made and nothing was spent.

- **The chunking guard, before any CSV work** (on commit `e434dff`, unchanged): the 87 filings
  read and chunked again with today's code give **14,224 chunks, the same as the stored scanned
  copies (`eval-golden-scanned`, `eval-financebench-scanned`), with 0 differing** in text (byte
  for byte), pages, section, token count or order, and 0 file hashes differing.
- **Migration `0008`:** the rule on `documents.source_format` also accepts `csv`; nothing else
  changes. A dump was taken first (`data/backups/rag_before_csv_20261208.dump`, 821 MB, all seven
  tables, not committed). Run up, down and up again: the rule was right at each step, and
  documents (1,234), chunks (67,142) and the embedding cache (44,323) hashed the same before and
  after every step. Downgrade refuses, in plain words, while a CSV document is stored.
- **The CSV reader** (`CsvParser` in `src/ingestion/formats.py`): decoded as the text reader
  decodes (`read_text_file`), parsed with Python's own `csv` module in strict mode (a file that
  does not parse is refused), each row one line with its cells separated by ` | ` (whitespace
  in a cell, line breaks included, collapsed; a `|` in a cell escaped). Invisible characters are
  stripped by `read_document`, as for every format. No new dependency.
- **The header** is the first row when every cell in it is filled and none looks like a
  number, an amount, a percentage or a date, and only if there is more than one row. This is a
  guess, made to lean towards a header: it takes the first row of an all-text file with no
  header for a header, which costs one repeated line a chunk, not lost meaning. `csv.Sniffer`
  was tried first and dropped: on a file whose columns are all text (`name,notes`) it finds no
  evidence and says there is no header, so the header was not repeated; two tests showed it.
- **Chunking** (`chunk_csv` in `src/ingestion/chunking.py`, used only by the CSV reader): whole
  rows packed up to the usual 800 tokens, the header line repeated at the top of every chunk and
  counted in the limit. A single row over the limit is cut by tokens, each piece under the header
  and labelled `row 7, part 1 of 3`. A header longer than half the limit is not repeated. Blank
  rows add nothing but are counted in the row numbers, as a spreadsheet counts them.
- **Citation:** the section field holds the file name and the row range, for example
  `("prices.csv", "rows 2-41")`; `prepare_document` puts the file name in front, for CSV only,
  because an upload's saved file has a generated name. The API locates a CSV passage as
  `prices.csv, rows 2-41`. The answer prompt's source line (`src/generation/answer.py`, measured
  and not touched) names it `prices.csv, section prices.csv > rows 2-41`, with the name twice.
- **Uploads:** `.csv` is accepted, saved under a generated `.csv` name, and must decode as text
  and parse as CSV, or it is refused as a file whose content does not match its name. The token
  limit applies as for every file, the repeated headers included. The UI accepts `.csv`.
- **The chunking guard, after the change: the same 14,224 chunks, 0 differing.** Both runs
  matched. That run was on the CSV change before the header rule was replaced (the Sniffer
  version). The replacement touched only `csv_has_header` and the one line of `CsvParser.parse`
  that calls it, which no other format reaches. **A third run, on the final code, matched too:
  14,224 chunks, 0 differing** (a first attempt was stopped by the machine for lack of memory and
  was run again with two workers instead of four).
- **Tests: 28 more, all free:** a CSV read and chunked with the header on every chunk, every row
  once and whole, each chunk's range exactly its rows, and rows packed as full as the limit
  allows; the header rule on six first rows (two headers, a number, a date, an amount, an empty
  cell); cited by the visitor's file name and
  rows; no header (numbers only), counted from row 1 with nothing repeated; a single row not
  taken for a header; a row longer than a chunk cut into parts under the header with its
  neighbours whole; a header too long to repeat; cells with line breaks and pipes, and blank rows
  counted; invisible characters stripped; three files named `.csv` that do not parse refused by
  the reader and by the upload; a file of blank rows refused; the token limit applied to a CSV;
  a CSV upload stored through the web login and cited by name and rows; the API's location for a
  CSV passage. The existing reader and chunking tests pass unchanged for every other format.
- **One existing test changed:** `tests/test_models_and_migration.py` pins the list of formats in
  the models to the migrations' list; it now includes `csv`. No reader or chunking test changed.
- **Breaks: 15 planted, 14 turned a test red and 1 is equivalent,** each file restored, all run
  against a suite that passed before each break (a first run was not: three new tests failed on
  the code, which made every break look caught; it was rerun after the fix). Caught: the file-name prefix applied to
  every format (the CSV path changing another format's chunks; the chunking guard, run with this
  break planted, also reported all 14,224 chunks of the 87 filings as differing), plain text cut
  by the CSV chunker, the header not repeated, rows numbered from 0, blank rows not counted, rows
  packed past the limit, a long row not cut, lenient parsing, the upload not parsing a CSV, the
  API showing a CSV as a section, the file name left out, the migration leaving `csv` out, every
  first row taken as a header, and a first row with numbers taken as a header. "Rows packed past
  the limit" was first missed: the chunker's own safety net halves an over-full chunk, so the
  limit held and only the packing got worse; a test now checks that no chunk could have taken
  the next row. Equivalent: a header taken from a single row gives the same one chunk, with the
  same text and range, as that row taken as a row.

### The end-to-end run and the isolation check: result (paid, $0.032931)

Both runs went through the real API, the real embedder and the real answer model, on the code
after the CSV change (`96521ab`), with the Streamlit screen of "The UI: result" above.

**The end-to-end run, 2026-12-09: $0.032136 spent against the $0.15 cap.**

- **Two sessions, not one workspace.** A session takes at most 5 files and the run has six, so
  the first session took the PDF, DOCX, TXT, Markdown and HTML files and the three questions on
  the sample, and a second session took the CSV file. Nothing else changed from what was fixed.
- **Six uploads, one per format, all stored. Nine questions** (one on each uploaded file, three
  on the sample), **all nine answered, each with at least one citation,** shown beside its
  passage with the passage's own location (its pages, section, or file name and rows), not a
  location the model wrote.
- **Spend:** at most $0.060038 reserved, $0.032136 settled, against an estimate of about
  $0.10. No reservation was left open.
- **The delete:** both sessions were deleted through the delete endpoint, and afterwards no
  document, chunk, cache, job or session row of either was left. The evaluation, red-team and
  sample workspaces' rows counted and hashed the same before and after.
- **The checks by eye in a browser passed.** The owner made the checks fixed above ("The
  end-to-end run: checks by eye in a browser") during the run: in an answer, a passage and a file
  name, the bare URL, the Markdown link and the HTML image were shown as plain text, character
  for character; nothing was clickable; no image was drawn and no request went to `example.com`.
- **These browser checks were made on the Streamlit screen, since replaced** (below). They say
  nothing about the React screen, which had its own checks by eye (see "The faults the checks by eye
  found, and what each one teaches").

**The isolation check, 2026-12-10: $0.000795 spent against a $0.05 cap.** Two sessions, each
with its own file. Nothing from either session appeared in the other, in either direction, and
each session's request for the other's upload job was answered as not found (404). Both sessions
were deleted afterwards, with no rows left, and the other workspaces' row counts were unchanged.
Two earlier attempts stopped at their first request, before spending anything: the API refused
a new session (HTTP 429) because five sessions had already started from this machine's address
within the hour, from the owner's own browser.

**What has changed since these runs.** The sessions and their tokens, the quotas, the two spend caps
and the ledger, the delete and the sweep are as they were: in `src/api/sessions.py` only a path in a
comment has changed. Everything else that changed is covered by free tests, not by these runs:

- `src/api/app.py` serves the React page, with security headers on every response; counts the
  connection's own address for the limit of 5 new sessions an hour, instead of the
  `X-Visitor-Address` header the Streamlit server sent in both runs; and has two more endpoints,
  `GET /uploads` and `GET /session`.
- `src/api/jobs.py` reads a file's type from its whole name, and deletes at start-up any upload a
  stopped process left behind.

### Decision: the browser UI in React instead of Streamlit (a change from the first design)

The first design built the browser UI in Streamlit, and it was built and tested that way
(`src/ui/app.py`, `tests/test_ui.py`, `.streamlit/config.toml`). It was replaced by a React
app, because the aim is an interface that looks like a professional product, and Streamlit's
fixed page layout and widgets give the look of a data demo that its theme settings cannot change
enough. **The Streamlit UI and its tests stayed in use** until the React app covered everything they
did and its tests proved the same rules, and were then removed, on 2026-12-21. The display
rules did not change: everything from the API and from an uploaded file is shown as plain text,
nothing in it is clickable, and nothing is loaded on its own. Decided on 2026-12-09. The
step-by-step plan, the stack and the five display guards (lint rules, a dependency allowlist,
rendering tests with hostile text, a Content-Security-Policy header pinned by a test, and the
checks by eye in a browser) were fixed before any React code was written.

**The visitor-address header went with Streamlit.** The API believed `X-Visitor-Address` only
from a loopback connection, because only the Streamlit server, on the same machine, talked
to it. With React the browser talks to the API directly, so the header was no longer needed, and
keeping it would have been a hole: behind a proxy on the same machine every request arrives from
loopback, and any visitor could have sent a made-up address with each new session and escaped the
limit of 5 sessions per address. The API now counts the connection's own address (behind a
proxy, the proxy's forwarded address, trusted only from the proxy).

The measured pipeline, the quotas, the spend caps and the stored data were not changed by this
decision.

**An incident while building the screens (2026-12-21):** `npx` was run from the wrong folder, so npm fetched and ran a deprecated stub package named `tsc` (2.0.4); its code was read and only printed a warning, and it was cleared from the npm cache without touching the project.

### The React screen: changes after the checks by eye

**The file list after a reload comes from the API.** The page kept its list of uploaded files in
memory only, so a reload emptied it while the files were still stored and still answered from. A
new endpoint, `GET /uploads`, lists the session's own files: those stored and those still being
processed, each in the same form as `GET /jobs/{job_id}`. A file that failed is not listed,
because nothing of it is kept. The page asks for the list when it opens with a session, and
follows any job still running. The browser keeps no copy: a copy could disagree with what the
API holds. The workspace comes from the session token only, as for every other endpoint.

**A PDF passage's pages are labelled "of the file".** Pages are counted from the start of the
file, so a passage shown as "pages 24-26" can sit on sheets that print another number, such as
19, after a cover and front matter numbered separately. The page now says "pages 24-26 of the
file", which is what a PDF reader's own page box counts. Only the label the API sends to the page
changed (`location` in `src/api/app.py`). The model's prompt still names pages as before, so the
measured pipeline and its results are unchanged.

*Possible later improvement:* extract the page number printed on the sheet and show that instead,
or beside it. It is not always present: some files carry no page labels, print none on some
pages, or start the count again in each section, so the count from the start of the file would
still be needed when there is none.

**A valid file with a very long name was refused as a type not accepted.** The API cut every name
to its first 200 characters and then read the extension from what was left, so a longer name lost
its extension before the check. The page's own check copied this step for step and refused the
file before sending it. The same cut let a wrong type through (a name ending in `.pdfxyz`, cut to
end in `.pdf`; the check of the file's content still followed), and made two files whose names
differ only after 200 characters count as one name, so the second was refused. Now both sides read
the extension from the name as it was sent, without its folders and otherwise unaltered. The name
kept for display is cut only past 255 characters, longer than a real file's name can be, and then
keeps its extension.

*What the tests missed.* One test pinned that the page's accepted extensions are the API's, and
they were. Nothing checked that the extension was read correctly from the name. Worse, a test on
each side held the cut name's verdict as the right one (197 characters and `.pdf`: refused), so
the two sides were proved to agree on a wrong answer. Agreement between two copies of a rule says
nothing about the rule. The tests now give each accepted type a very long name and expect it
accepted, and expect a wrong type refused at the same lengths.

One consequence of reading the name unaltered: a name with an invisible character after its
extension (`notes.htm` and a zero-width space), which cleaning used to repair, is now refused.

**The meters show the API's counts.** The page counted files and questions itself and kept the
numbers in the tab, where they could differ from the counts the quotas are checked against. A new
endpoint, `GET /session`, gives the session's end and the files and questions it has used. The
page asks on opening and after each upload and question, and keeps only the token in the tab.

**A session ends only when the API says so.** The page took the last minute as already over, and
trusted the computer's clock. It now shows "Less than a minute left" until the time is up, then
asks the API, and shows the ended banner only on its refusal.

### The faults the checks by eye found, and what each one teaches

When the owner first opened the React screen in a browser, every web test passed. Using the page as a
visitor would found these faults, all since fixed. The long file name, the meters and the end of a
session are described above; this table is the record of why no test had seen them.

| What was seen | The cause | Why the tests passed | What it teaches |
| --- | --- | --- | --- |
| After every reload the page acted as if it had no session: the meters and the "Delete session" button vanished. The tab still held the session's token, and the files and the quota lived on; the page only failed to read its own record of them back | The client read the kept counts as its module loaded, before the small type checks that reading needs were defined. The error was swallowed by a `catch` meant for a browser that refuses storage, so it looked like "nothing kept" | They reset the client's state by hand before each case, which read the counts a second time, after everything was defined. The one reading that failed was the only one no test made | Test what the browser does first, not a helper that does it again. A test now loads every module afresh. A `catch` that hides one expected fault hides the unexpected ones too |
| "Start again" did nothing once a session had expired | It cleared the page, then read the same expired session back from the tab | The test checked that the banner appeared, and never pressed its button | A message that offers a way out is only half tested until the way out is taken |
| A valid file with a very long name was refused; a name ending in `.pdfxyz` could be cut to end in `.pdf` and pass the check on its type | Both the API and the page cut the name to 200 characters before reading the extension | One test on each side held the cut name's verdict as the right one | See below: two sides agreeing is not the same as being right |
| A long file name widened the documents panel and broke the layout; the page scrolled sideways at phone width | Grid columns grow to fit their longest word unless told not to, and the example questions could not wrap | The tests' browser draws nothing: it has elements and styles, but no widths | Layout is seen only in a real browser. Tests can pin the styles it depends on, and say that this is all they do |
| The questions meter wrapped onto a second line | A fixed width, too narrow for "Questions 0 of 30" | The same | The same |

**The contract test proved only that both sides agreed, and they agreed on a wrong answer.** The page
checks a file before sending it, so that an obvious refusal comes at once, and tests hold the page's
rules equal to the API's: the same extensions, the same size, the same sentences. For long names the
page had copied the API's fault, and the tests confirmed the copy. A test that compares two copies of
a rule catches one of them drifting. It cannot catch both being wrong, and it makes a wrong rule look
twice as sure. The rule itself needs a test of its own against what should happen, stated without
looking at either copy: a valid file of each accepted type, with a long name, is accepted.

**Why a number the page keeps itself can lie.** The page first kept its own list of files, in memory,
and its own counts, in the tab. Each was right only while the page saw everything that happened. A
reload emptied the list while the files were still answered from. Anything the page missed or
misjudged would have left its counts apart from the ones the quotas are checked against, with nothing
to show it. The number that matters is the one the API refuses by, so the page now asks for it
(`GET /uploads`, `GET /session`) and keeps only the token. The cost is one small request after each
upload and question, and the meters appear a moment after the page does.

### The design pass

**The problem, as judged by eye.** The screen worked and every check had passed, and it still looked
basic: one weight of text on near-black, no accent colour, the same space between everything, a dashed
rectangle to drop files on, and the name in plain text. The components were right. What was missing
was art direction.

**The direction.** The product shows evidence, so the evidence carries the design.

- **One accent** (`#0B6B63`, or `#5BCBBB` on dark), with two meanings only: this passage is cited, and
  this is the main action. It also marks what is in progress or has the focus. Session meters,
  headings and passages the answer did not cite stay neutral.
- **Two typefaces.** The model's words are in Inter, a document's in Source Serif 4, so the two are
  told apart before a word is read. The serif was the one new package
  (`@fontsource-variable/source-serif-4` 5.3.2). It has Inter's publisher and repository, signed
  provenance that matched the downloaded file, the SIL Open Font License, no install script and no
  dependencies. It was added to the allowlist on purpose, and is built into the page, never fetched.
- **Contrast of size.** The largest text was 1.3 times the smallest (16 and 12 pixels); it is now 3.3
  times (40 and 12). Claims and their passages share the width two to three.
- **Depth from borders and shadows.** A card differs from the page behind it by only about 1.1 to 1 in
  either mode, so colour alone cannot separate them. On the page, its cards and its passages, body text
  has a contrast of at least 14 to 1 and secondary text at least 5.9 to 1.
- **A mark** of two brackets around a line, a cited line, drawn as shapes because the display rules ban
  image elements.

**The whole visual rebuild passed every existing test unchanged:** all 173 web tests, the lint rules and
the content security policy, with nothing edited but the allowlist. That is worth recording in both
directions. The tests hold what the page does and says, so its look could be replaced without touching
them. For the same reason they say nothing about whether it looks right, which was judged from
screenshots in a real browser, in light and dark, at 1280 and 390 pixels.

**What looking at it changed next:**

- The opening words now go as soon as the API has taken a file or there is text in the question box,
  not at the first answer. The sample's card hides while the session has a file.
- On a phone the top bar takes two rows (85 pixels) instead of three (125).
- **The delete dialog had its buttons in a different order on a phone,** with the red Delete on top. The
  copied-in dialog component stacked them in reverse. Cancel now comes first everywhere and has the
  focus when the dialog opens, and a test pins both.
- With a file uploaded and nothing asked yet, most of a wide page is empty. That was looked at and left:
  the answer goes there, and closing the space up would move the question box when it arrives.

### The web app as it stands

What was fixed before any code ("Decisions", above) holds, with these changes since:

- **A reload no longer starts a new session** (decision B). The token is kept in the browser tab's own
  storage, so it survives a reload and is not shared with other tabs.
- **The screen is the React app** in `web/`, served by the API as built files (decision H). The
  Streamlit screen, its tests and its settings are removed, which took 8 packages out of the lock file.
- **The new-session limit counts the connection's own address** (decision C). The header that named
  another address went with Streamlit. **Until 2026-12-25 it could still be bypassed:** uvicorn
  believes `X-Forwarded-For` from this machine unless told otherwise, and replaces the address before
  the app sees the request, so a made-up address in that header got a new count each time. A request
  with a forwarded address is now refused a session unless `FORWARDED_ALLOW_IPS` names the proxies to
  believe (`*` and `/0` name none). The tests go through the real server, which is where the fault was.
- **A file left by a crash is deleted at the next start** (since 2026-12-25). Before, it stayed in the
  temporary folder for good. The rest of an interrupted upload is in the database: the job, marked
  failed; the vectors already paid for, which go with the session; the open reservation, settled as
  spent; and the file's pages and tokens, which stay counted against the session.
- **Two endpoints were added** for what the page used to keep itself: `GET /uploads` and `GET /session`.
- **Every response carries a content security policy** that loads from the app itself only, and no
  cross-origin header is ever sent.
- **The page's fakes are checked against the real API.** A Python test drives the real app through all
  seven endpoints and writes each reply's shape to a file. The page's tests fail if a fake reply
  differs from it. This covers the shape of replies, not of requests, and not every combination.

The sessions, the quotas, the two spend caps, the retention sweep and the delete are as recorded in
their own sections above. The rules in `src/api/sessions.py` have not changed since the end-to-end
run and the isolation check; what changed around it is the address, the two endpoints and
the clean-up at start-up listed here, and the reading of long file names in `src/api/jobs.py`.

**Each question is answered on its own, on purpose.** The page sends the question and its source, and
nothing of the questions or answers before it. Every score in these notes was measured on questions
that stand alone, so a prompt that carries a conversation would be a pipeline nobody has measured, and
its cost and its worst case would grow with every turn. A follow-up such as "and the year after?" needs
rewriting into a whole question first, and the rewrite step is on hold (row 12, part two).

**A run on the finished screen, 2026-12-23: $0.009082.** The public NIST document was uploaded through
the real page in a real browser and one question asked, for the picture in the README. The file was
stored, the answer came back with its claim cited, the browser made no request to any other address,
and the session was deleted from the page. This is one question, not a measure of quality.

**Spend.** The web app's ledger holds $0.093475 of its $15.00: the sample document, the end-to-end run,
the isolation check, this run, and the owner's own checks by eye.

**Limits, stated now:**

- Answer quality on uploaded documents is not measured. The scores come from fixed questions on PDFs.
- The evaluation code, the ingest command, the question command and the migrations still connect as a
  superuser (`DATABASE_URL`), so row-level security binds them only inside the scoped transactions. The
  web app does not use that connection.
- A new tab starts a new session, and closing the tab loses the way back to the files, which stay
  until the sweep.
- An upload being processed is lost if the server restarts. Uploads run inside the server, with no
  queue that outlives it. The job is marked failed with its reason, and still counts as a file.
- The address behind the new-session limit is the connection's own. Behind a proxy no session starts
  until the proxy is named in `FORWARDED_ALLOW_IPS`, and a public server needs a size cap in front of the API.
  Both belong to deployment, which is not built.
