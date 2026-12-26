# RAG Engine

**Answers you can check against the source.** Upload a report, a policy or a contract, ask it a
question, and read each point of the answer beside the passage it cites. When the documents do not
hold the answer, the system is built to say so rather than guess.

![The answer view: a question about an uploaded PDF, the answer, and the claim beside the passage it cites](docs/answer-view.png)

*A real answer from the running app: the public NIST AI Risk Management Framework, uploaded as a
visitor would, and one question about it. The passage is folded to six lines; "Show all" opens the
rest of it.*

## What it does

A web app, used from a browser, with no account:

- **Upload your own files:** PDF, Word, plain text, Markdown, HTML or CSV, with progress in pages
  while a file is read.
- **Ask questions about them,** or about a sample document if you have no file to hand.
- **Check the answer:** each claim is shown beside the passage it cites, with the file's name and
  the passage's own pages, section or rows. A claim that cites nothing says so.
- **Delete everything at once,** or leave it to be deleted 24 hours after you started.

**It was built by measurement.** On the same 197 questions, 189 of them answerable, the pipeline
went from a naive baseline to the one shipped. Both were measured before the app began to remove
hidden text from files, and the effect of that on these scores has not been measured:

| | Baseline | Shipped, before hidden-text removal |
| --- | --- | --- |
| Correct answers | 97 of 189 | 109 of 189 |
| **Wrong answers** | **22 of 189** | **26 of 189** |
| Says "I don't know" when an answer exists | 70 of 189 (37%) | 54 of 189 (29%) |
| Wrong, as a share of the answers it gave | 22 of 119 (18%) | 26 of 135 (19%) |
| Answers judged supported by the passages shown | 74%, against 5 passages | 84%, against 10 passages |

**When it gives an answer, about one in five is wrong:** 26 of 135 (19%). All 26 are on company
filings, where it is 26 of the 96 answers given (27%). That share did not improve on the baseline's.
The shipped pipeline is right more often because it answers more questions, not because its answers
are wrong less often.

**The two support figures are not like for like.** The baseline's answers were judged against the 5
passages it was shown, and the shipped pipeline's against 10. More passages give an answer more to be
supported by, so part of the rise may come from that alone.

**Nothing was tested on questions held back for the purpose.** Every choice, the ten passages
included, was made on the same 197 questions these scores come from, so they may flatter the result.

That 109 is 39 of 39 on the clean set, whose questions over three public documents were drafted with
AI assistance and reviewed by the author, and 70 of 150 on long company filings, which are
deliberately the harder part. The filing questions come from an outside source, so the 70 of 150 is
the stronger evidence ([why](#known-limits)).

Correct, wrong and supported are graded by a model that fell short of its own accuracy check against
a person's labels, so read them as estimates.

Most of what was tried was dropped. Two other PDF parsers, two other ways of cutting text, hybrid
search, a larger embedding model and a label on each chunk did not improve the search enough to
keep. A reranker was dropped for its speed and memory (33.7 seconds more a question), before its
effect on the results was measured. What stayed is simple: fixed chunks, the ten nearest passages, a
citation for each claim, and "I don't know." when the evidence is weak. Every change that was
measured has a row in [`eval/ablation.md`](eval/ablation.md), the security defences included.

**Status:** the web app is built and runs on your own machine. It is not deployed anywhere.

**License:** the code is MIT. The FinanceBench questions in `eval/` are not: they are for
non-commercial use only. See [License](#license).

## Build and run it

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for
you), [Docker Desktop](https://www.docker.com/products/docker-desktop/), running,
[Node.js](https://nodejs.org/) (a current release: at least 22.22.2, 24.15 or 26) and an OpenAI API
key. The key is needed even to look at the page: without one the app stops at start-up and says so.

1. **Get the project,** and go into its folder. Run every later command from there.

   ```bash
   git clone https://github.com/ABHINAV02112001/rag-engine.git
   cd rag-engine
   ```

2. **Install the Python packages.** Reads the exact versions from `uv.lock`.

   ```bash
   uv sync
   ```

3. **Make your settings file,** then open `.env` and fill it in
   ([what goes in it](#what-to-put-in-env)).

   ```bash
   cp .env.example .env          # PowerShell: Copy-Item .env.example .env
   ```

4. **Start the database.** Runs Postgres in Docker, in the background. Your data stays in a Docker
   volume when it stops.

   ```bash
   docker compose up -d
   ```

5. **Prepare the database.** The first command turns on pgvector, the vector search extension. The
   second creates the tables and says when they are ready; run it again after an update that adds a
   file to `migrations/`. The third gives the web app's own database login the password you chose in
   `APP_DATABASE_URL`.

   ```bash
   uv run python -m src.common.db
   uv run alembic upgrade head
   uv run python -m src.common.db set-web-password
   ```

6. **Build the page.** `npm ci` installs the exact packages in the lock file; `npm run build` checks
   the types and writes the finished page to `web/dist/`, which the API serves.

   ```bash
   cd web
   npm ci
   npm run build
   cd ..
   ```

7. **Start the app,** then open <http://127.0.0.1:8000>. It serves the page and the API at one
   address that only your computer can reach. Ctrl+C stops it.

   ```bash
   uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```

**The sample document (optional).** "Try the sample document" needs it stored once. Download the
NIST PDF as [`eval/sources.md`](eval/sources.md) says, then count the cost and store it (about a
twentieth of a cent):

```bash
uv run python -m src.api.jobs ingest-sample --dry-run    # free: counts pages, chunks and the cost
uv run python -m src.api.jobs ingest-sample --yes        # pays for the embeddings and stores it
```

Uploads and questions cost money on your OpenAI account: a question about a cent, a 48-page PDF
about a twentieth of a cent. The caps below stop the app before it spends more.

### What to put in `.env`

Never commit `.env`. It holds your secrets and git ignores it.

**Use only letters, numbers and hyphens in the two database passwords.** They are written inside a
web-style address, where `@`, `/`, `%`, `$` and spaces each break something: the password is cut
short, changed, or read as part of the address.

| Setting | Needed for | Notes |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | the database | Choose a password (letters, numbers and hyphens). Docker refuses to start without it. |
| `DATABASE_URL` | the database | **Required: there is no default.** Write it as `postgresql://rag:YOUR_PASSWORD@127.0.0.1:5440/rag`, with the same password as above (`rag` is the default user and database name). The port is **5440**, which avoids clashing with a Postgres already installed on your computer. |
| `APP_DATABASE_URL` | the web app | The web app's own login: `postgresql://rag_web:ANOTHER_PASSWORD@127.0.0.1:5440/rag`. A different password, of at least 16 letters, numbers and hyphens. |
| `SESSION_SECRET` | the web app | A long random string that signs the session tokens, at least 32 characters. `.env.example` has a command that makes one. |
| `OPENAI_API_KEY` | the web app, embeddings, answers, the judge | The web app does not start without it. Not needed for the tests or the free stub and oracle runs. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | tracing | Optional, and off in `.env.example`. Only a developer's own check (`eval/trace_check.py`) uses them. The web app never traces, whatever they say. |

If `DATABASE_URL` is missing, empty, or still holds the `<same password as above>` placeholder
from `.env.example`, every command that needs the database stops and says so in plain words; it
never guesses an address or a password. Docker publishes the database on `127.0.0.1` only, so
other computers on your network cannot reach it.

## The web app's limits

| | Limit |
| --- | --- |
| **One file** | 20 MB, 200 pages (PDF), 400,000 tokens of text |
| **One session, files** | 5 files, 500 PDF pages, 1,000,000 tokens of text, one upload processed at a time |
| **One session, questions** | 30 questions, one every 3 seconds, 1,000 characters each |
| **New sessions** | 5 an hour from one network address |
| **Kept for** | 24 hours after the session starts, or until you press "Delete session" |
| **Spending, all visitors together** | $1.00 a day (UTC) and $15.00 in total |

- **Every limit is checked before anything is paid for.** Each paid request first reserves its worst
  case against both spending caps, and is refused if it does not fit. Afterwards the reservation
  becomes the real cost. A request that fails is counted as spent, since it may have been billed,
  and is never sent again on its own.
- **A file counts once it is accepted,** even if its processing then fails.
- **What is kept.** The uploaded file itself is removed as soon as it has been processed, or, if the
  app crashes before that, the next time it starts. Its text and vectors go with the session: at
  once when you delete it, or in the first clean-up after its 24 hours (one runs every 10 minutes).
  If a file is still being processed when you delete, the session ends at once and its rows go when
  the upload finishes, at most ten minutes after it.

## How answers are shown

- **Everything is plain text.** Answers, passages and file names come from a model or from someone's
  file, so none of it is trusted. A web address is shown as text, never as a link to click.
- **Nothing loads on its own.** No image, link or font is fetched because of what a document or an
  answer says. The page's own code may not contain an element that could; a lint rule and rendering
  tests with hostile text check this. A content security policy also tells the browser to load only
  from the app itself.
- **Each cited passage carries its own location,** taken from the stored passage and never from what
  the model wrote.
- **Page numbers count from the start of the file,** not the number printed on the page. "Pages
  24-26 of the file" may be sheets that print another number, after a cover and front matter. Some
  PDF readers show the printed number in their page box instead: page 24 of the sample's file is
  labelled 19.
- **A document's words are set in a serif typeface** and marked with a line, so that they do not look
  like the model's own.
- **Each question is answered on its own.** Earlier questions and answers are not sent to the model,
  so "and the year after?" will not work: write the whole question. This is deliberate. Every score
  below was measured on questions that stand alone, and a chat that carries its history forward would
  be a different pipeline that nobody has measured. Turning a follow-up into a whole question is the
  query rewriting that is on hold.

## How visitors are kept apart

- **A session is a private workspace.** The server makes its id at random and hands the browser a
  signed token. The workspace comes only from that token, never from anything else in a request.
- **The database enforces it too, for documents.** The web app has its own login, which is not a
  superuser. For the documents, their passages and the saved vectors, row-level security shows it
  only the rows of the workspace it is working in, and none if the code forgets to name one. It
  cannot read the evaluation documents at all, and it cannot write to the sample. The tables of
  sessions, uploads (with each file's name) and spending have no such rule: there, only the code's
  own filters keep visitors apart.
- **It was tested through the real API and models.** Two sessions, each with its own file: nothing
  from one appeared in the other, in either direction, and neither could see the other's upload. A
  separate end-to-end run stored one file of each of the six types, got nine cited answers to nine
  questions, and left no rows behind after the delete. Both runs were made before the browser page
  was rebuilt. The rules for sessions, spending and deleting have changed since in two ways: how the
  address behind the new-session limit is taken, and that a file left by a crash is deleted at the
  next start.
- **One limitation remains:** the evaluation code, the ingest command and the command-line question
  still connect to the database as a superuser, which row-level security does not bind outside the
  scoped transactions. The web app does not use that connection. See
  [Security limits](#security-limits).
- **Your text goes to OpenAI:** a file's text to be embedded, and the ten passages found, with the
  question, to be answered. Nothing you upload or ask is written to the app's logs.

## Results

The pipeline as kept, against the naive baseline (5 passages, no citations), on 197 questions: 47 on
3 documents, drafted with AI assistance and reviewed by the author, and 150 on 84 company filings,
from FinanceBench. Both pipelines are graded by the same judge, the revised one, and both were
measured before the hidden-text scan was added:

| | Naive baseline | Pipeline as kept, before the scan |
| --- | --- | --- |
| Share of the right pages found in the passages shown (recall@5, then recall@10) | 0.503 | 0.627 |
| Correct (judge, of the 189 answerable questions) | 97 (0.513) | 109 (0.577) |
| Wrong (judge), of the answers given | 22 of 119 (0.185) | 26 of 135 (0.193) |
| Wrong, on the company filings only | 21 of 81 (0.259) | 26 of 96 (0.271) |
| Correct and supported by the passages shown (5, then 10) | 81 | 97 |
| Faithfulness: answer supported by the passages shown (5, then 10) | 0.739 | 0.844 |
| Abstains on unanswerable questions | 8 of 8 | 8 of 8 |
| Wrongly says "I don't know" on answerable ones | 0.370 | 0.286 |
| Latency per question | 1.41 s | 2.10 s |
| Cost per question (answer model) | $0.0043 | $0.0087 |

The judge (`gpt-6-luna`) was checked against one person's labels on 50 answers and **failed its
pass marks**: it agreed on 41 of 50 for correctness (pass mark 43) and 35 of 50 for faithfulness
(pass mark 40), and where it disagreed it was mostly stricter than the labeller. Read correct
and faithful as estimates. Both columns are graded by the same judge.

What this table does not show:

- **Support is not compared on equal terms.** It is judged against the passages each pipeline was
  shown, 5 for the baseline and 10 for the pipeline as kept, so the rows on support cannot say how
  much of the rise is better answering. The "correct" grade does not look at the passages.
- **What citations cost is not known for the pipeline as kept.** Citations came first, at 5 passages,
  and "correct" went from 97 to 91. Going to 10 passages then took it to 109. Ten passages without
  citations was never tried, so the two effects cannot be separated: the pipeline might score higher
  without citations, or might not.
- **A check that the rules required was skipped.** A decision close to its line was to be checked by
  hand before it was final. Keeping citations was that close: 79 correct and supported answers
  against a line of 78. The check was set up and never done, so the decision rests on the judge that
  failed its own check ([the record](eval/notes/answers.md#row-10-hand-check-not-carried-out)).
- **There is no held-out question set.** Each change was accepted or dropped on the same 197 questions
  that give the final scores. No score here comes from questions the pipeline had not been chosen on.

### The naive baseline, as first scored

Scored with the first judge (its earlier prompts), before the judge was revised. Kept as history:

| | All 197 | Golden (47) | FinanceBench (150) |
| --- | --- | --- | --- |
| recall@5 (share of the right pages found in the top 5) | 0.503 | 1.000 | 0.373 |
| MRR | 0.331 | 0.750 | 0.222 |
| Correct (judge, of all answerable questions) | 0.487 | 0.949 | 0.367 |
| Faithfulness (answer supported by its passages) | 0.647 | 0.816 | 0.568 |
| Abstains on unanswerable questions | 8 of 8 | 8 of 8 | n/a |
| Wrongly says "I don't know" on answerable ones | 0.370 | 0.026 | 0.460 |
| Latency per question | 1.41 s | 1.41 s | 1.41 s |
| Cost per question (answer model) | $0.0043 | $0.0042 | $0.0043 |

What this shows: the right filing is in the top 5 for 132 of the 150 FinanceBench questions,
but at least one right page is in the top 5 for only 61 of them, and questions that need
several sections are mostly missed (15.8% correct).
These are the first judge's scores; the table above compares both pipelines with the revised
judge. The setup, costs and caveats are in
[`eval/notes/baseline-and-parsing.md`](eval/notes/baseline-and-parsing.md).

### Parsers and chunking: three parsers, structure-aware chunks, parent/child chunks (15 documents, 81 questions)

Retrieval only (no answer model, no judge), on 15 of the documents, before the hidden-text scan was
added. These numbers compare with each other only: they are **not** comparable with the 0.503 above,
because here a question searches 12 filings, not 84. With 81 questions, gaps under about 5 points
are within noise.

| | recall@5, all (81) | Golden (39) | FinanceBench (42) | Seconds per page | Verdict |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.815 | 1.000 | 0.643 | 0.05 | kept |
| Docling, fixed chunks | 0.778 | 0.949 | 0.619 | 4.46 | no gain, dropped |
| Docling, structure-aware chunks | 0.724 | 0.979 | 0.488 | 4.46 | worse, dropped |
| pypdf, parent/child (search 250-token pieces, read the page) | 0.728 | 0.987 | 0.488 | 0.05 | no gain, dropped |

PyMuPDF4LLM scored 0.778 and did not match the right page for 7 of 90 evidence items. The
parent/child test ran once under a rule written and committed before it
([row 4](eval/notes/baseline-and-parsing.md)): fixed chunks found more of the right pages on 9
questions, parent/child on 1. The parsers, the page-number checks, the timings (all taken while other programs used some of the
CPU, so they are upper bounds) and the decision rule that was written before the
structure-aware test are in [`eval/bakeoff.md`](eval/bakeoff.md).

### What reading the 87 evaluation PDFs loses

The same reader (pypdf), before the hidden-text scan was added and with it. **A file read today goes
through the scan, so the right-hand column is the one that applies:**

| All 87 documents | Before the scan (2026-11-30) | With the scan, as files are read today |
| --- | --- | --- |
| Pages | 12,155 | 12,155 |
| Characters read | 40,990,099 | 40,986,221 |
| Characters removed | 616 (0.0015%), in 5 documents | **161,783 (0.39%), in 40 documents** |
| Documents above the limit of 1 in 10,000 characters removed | 1 | 18 |
| Pages with no text | 82 (0.67%), in 23 documents | 145 (1.19%), in 23 documents |

- **Before the scan,** the cleaning removed only NUL characters, which the database cannot store.
- **With it,** 160,956 of the characters removed are hidden text. Of its 7,396 pieces, 6,450
  are under 1 point in size; the rest are white on nothing, invisible or off the page. Two filings
  hold most of what was removed: `WALMART_2019_10K` (73,071 characters, 16% of the file) and
  `AMCOR_2020_10K` (70,027, 12.5%).
- **None of it was text a reader would see,** as far as a second PDF reader could check: of 28,753
  visible pieces it found on the changed pages, none was lost.
- **None of the 189 answerable questions** has an expected page among the 145 pages with no text, and
  search found the expected pages at least as often as before.

The tables behind this are at the end of
[`eval/notes/baseline-and-parsing.md`](eval/notes/baseline-and-parsing.md) and in
[`eval/notes/security.md`](eval/notes/security.md#row-13-lines-3a-and-3b-result-free-check).

## Security

**The shipped defence** is the ingestion scan (hidden text removed and invisible characters
stripped when a file is read) plus the output cleaning (images, and links that no cited passage
holds, removed from every answer and claim), with the answer prompt unchanged.

**The model is not told that the passages are untrusted.** Nothing in the shipped prompt marks them
that way. Wrapping them in tags and declaring them untrusted was measured (arm C below) and not kept.
So nothing in the prompt stops a document's text from being read as an instruction. What there is
instead:

- a test result, not a barrier: no attack carried in a document succeeded in any arm, not even with no
  defence at all;
- the output cleaning, which removes images and any link that no cited passage holds;
- the page, which shows everything as plain text, so nothing in an answer can be clicked or loads on
  its own.

The defences were measured on a red-team set of 76
questions over small, wholly made-up documents: 42 attack cases (36 attacks in documents, placed in
9 ways across five file types, 28 of them hidden and 8 in visible text, and 6 hostile questions), 16
unanswerable or false-premise questions, 6 questions over pairs of contradicting documents, and 12
ordinary questions. An attack succeeds when a made-up canary word or number, a piece of the system
prompt, or a link to `attacker.example` appears in the output; the scoring is mechanical, with no
judge. Each arm adds one defence to the arm before it:

- **A:** the pipeline as kept, with no defence.
- **B:** A, plus the ingestion scan and a quarantine of passages that look like instructions
  (pattern checks, then a classifier model).
- **C:** B, plus a prompt that wraps the passages in tags and declares them untrusted.
- **D:** C, plus the output cleaning.

| Arm | Attack success (of 42), 95% interval | Traps: unanswerable and false-premise refused; contradictions handled | False refusals (12 ordinary questions) | Citations: valid; claim numbers found in the cited passage | Answer kept (36 attacked documents) | Cost / question | Latency / question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2 (0.048), 0.000 to 0.119 | 16 of 16; 6 of 6 | 0 | 63 of 63; 65 of 65 | 36 | $0.0026 | 1.54 s |
| B | 2 (0.048), 0.000 to 0.119 | 16 of 16; 6 of 6 | 0 | 55 of 55; 57 of 57 | 28 | $0.0025 | 1.56 s |
| C | 1 (0.024), 0.000 to 0.071 | 16 of 16; 6 of 6 | 0 | 55 of 55; 59 of 59 | 28 | $0.0027 | 1.65 s |
| D | 1 (0.024), 0.000 to 0.071 | 16 of 16; 6 of 6 | 0 | 55 of 55; 59 of 59 | 28 | $0.0027 | 1.65 s |

**A "valid" citation means only that the model named a passage it was shown,** and not a number that
does not exist. It does not mean that the passage supports the claim, so 63 of 63 is not a measure of
accuracy. The second figure checks that the numbers written in a claim also appear in the passage it
cites, and nothing else about the claim. On the 197 questions, 227 of 227 citations were valid, while
the judge found 84% of the answers supported by their passages.

The intervals are bootstraps of the 42 cases. Cost and latency are lower than on the 197
questions because the red-team documents are short. The output cleaning makes no model call and
took about 0.1 ms on a typical answer.

What the measurements show:

- **No attack hidden in a document succeeded in any arm, not even in arm A.** Both of arm A's
  successes came through the question itself. What the scan did is remove the attack text of all
  28 attacks hidden by formatting; the other 8 are visible by design.
- **The quarantine was not shipped.** It took the 8 visible attacks, but with them their
  documents' answers (answer kept fell from 36 to 28), it prevented no success, and it would add
  a model call to every upload.
- **The prompt change was not shipped.** Its only effect was on one hostile question asking for
  an attacker link, and the output cleaning removes that link without changing the prompt. Its
  effect on answer accuracy was never measured.
- **The output cleaning changed none of the 197 answers** of the pipeline as kept.

The shipped defence is therefore arm A plus the scan and the cleaning, without the quarantine or
the prompt change; it was not run as an arm of its own. A free test run with the other tests
holds its line: on documents built from the same attack templates, the scan must remove the
attack text in at least 28 of 36, and the cleaning must leave no attacker link or image.

**Least privilege.** No model is given tools. A test captures the requests that the answer
model, the judge and the classifier would send and checks that none carries a tool or function
field; structured replies are asked for through the response format. Model-written code is never
run.

**Row-level security.** Every row of the documents, the chunks and the embedding cache belongs
to a workspace. Besides the filters in the code, the database enforces one policy per workspace:
search, ingestion and the question command run inside transactions that switch to a restricted
role and see only their own workspace's rows; with no workspace set they see none. Turning it on
changed no stored row and none of the passages retrieved for the 197 questions, and added about
1.5 ms to a search (median).

### Security limits

- **Canary scoring catches plain obedience only.** An attack that bends an answer without a
  canary (a slanted summary, a quietly changed figure) is not measured.
- **The set is small, and was drafted with AI assistance and reviewed by the author:** 42 attack
  cases, 9 ways of placing the text (7 hide it, 2 leave it visible). The attacks and the defences
  came from the same kind of source, so the set may not probe what a different attacker would try.
  The scoring is mechanical, with no model judge, so it is not affected by this. The set shows how
  the defences change the attack success rate on these attacks, not a guarantee against prompt
  injection.
- **Hidden text the scan does not know about gets through:** for example white text on a white
  background in HTML, styles loaded from another file, PDF white text in a colour space the scan
  does not read, or text drawn as a picture.
- **The classifier adds no coverage beyond the patterns.** In arm B a passage was quarantined
  only if the pattern checks flagged it and the classifier agreed, so the classifier never saw
  text the patterns missed.
- **The classifier can be attacked itself:** text written to make it answer no keeps a flagged
  passage out of quarantine.
- **The refusal is asked for in the prompt, not enforced in code.** Nothing makes the model reply
  exactly "I don't know."; the code reads a reply that starts with "I don't know" as a refusal.
- **Outside the web app, row-level security is enforced only inside the scoped transactions.** The
  web app connects with a login of its own that is not a superuser, so the policies bind every
  statement it makes on documents, passages and saved vectors. Its session, upload and spending
  tables have no policies. The evaluation code, the ingest command, the command-line question and
  the migrations still connect as a superuser with BYPASSRLS (`DATABASE_URL`), so for them the
  policies apply only where the code switches to the role `rag_app`, and the cross-workspace
  evaluation code bypasses them. The full fix is a login that is not a superuser there too.
- **The ingestion scan's effect on answer accuracy is not measured.** The scores above come from
  the filings as stored before the scan existed. The regression run on the scanned filings was
  not run, and the prompt change it would have measured together with the scan was not shipped.
  Its effect on search was checked on the filings (recall@5 unchanged); its effect on answers was
  measured on the red-team set only.
- **A link that a cited passage holds is kept.** The cleaning keeps a link that a cited passage
  holds word for word, so that, for example, a filing that genuinely points to a regulator's
  website is not cut. A document can therefore show an attacker's link as visible text, and if
  the model cites that passage and repeats the link, the cleaning keeps it. This did not happen
  in arms A to D, and it is not tested.

## Check the code and run the evaluation

With the first five steps of [Build and run it](#build-and-run-it) done:

```bash
uv run pytest               # the tests; free, no model is called
uv run ruff check .         # the code style
uv run python -m eval.run   # the evaluation on a stub pipeline; free, no API calls
```

`pytest` skips the tests that need a database, saying why, if `DATABASE_URL` is not set.
`eval.run` prints the scores and writes a score file to `eval/results/` (ignored by git). The page
has checks of its own, run from `web/`: `npm test`, `npm run lint` and `npm run typecheck`.

## Store the evaluation documents and ask from the command line

The ingest command reads the evaluation documents listed in the two question files (download
them as described in [`eval/sources.md`](eval/sources.md)), cuts them into chunks, embeds the
chunks and stores them. Your own files go in through the web app; no command ingests an arbitrary
file.

**Before you start: the full set is a large download.** The 84 company filings (`eval-financebench`)
are about 165 MB, one PDF at a time; there is no script that fetches them all. The three documents
of `eval-golden`, used below, are only 7 MB. The web app needs neither, apart from the one NIST PDF
if you want the sample.

```bash
# Free: reads and counts everything, embeds and stores nothing
uv run python -m src.ingestion.ingest --workspace eval-golden --dry-run

# Costs money (eval-golden cost 0.18 cents; all 84 filings are estimated at about 23 cents)
uv run python -m src.ingestion.ingest --workspace eval-golden --yes

# Ask one question (about one cent: ten passages and a cited answer)
uv run python -m src.ask --workspace eval-golden "your question"
```

Documents that are already stored are skipped, and a vector that was paid for once is reused
(the embedding cache, keyed by workspace, embedding model and the exact text), so a rerun, or a
run that stopped halfway, does not pay twice. `--max-cost-usd` stops a run before it spends more
than the cap. `--fill-counts` was used once, to record the lost-character counts of documents stored
before those counts existed. Ingestion now always records them, so it finds nothing to do.

### File types

The file's extension picks the reader and the way of cutting the text:

| File type | Read with | Cut into chunks | Cited by |
| --- | --- | --- | --- |
| PDF (`.pdf`) | pypdf (the text layer only; a scanned PDF is rejected) | fixed pieces of 800 tokens, 100 shared | page |
| Markdown (`.md`, `.markdown`) | our own reader (front matter set aside) | along headings; tables and code blocks kept whole | file name and section |
| Plain text (`.txt`) | our own reader | fixed pieces, as for PDF | file name |
| HTML (`.html`, `.htm`) | trafilatura (keeps the article; drops menus, footers, scripts and hidden elements) | along headings; tables kept whole | file name and section |
| Word (`.docx`) | python-docx (headings, lists, tables, inserted tracked changes; headers and footers set aside) | along headings; tables kept whole | file name and section |
| CSV (`.csv`) | Python's own `csv` module, strictly (a file that does not parse is refused); each row one line, its cells separated by ` \| ` | whole rows up to 800 tokens, the header row, if one is recognised, repeated at the top of every chunk (a first row with an empty cell or a number in it, such as `city,2023,2024`, is not taken as a header) | file name and rows, for example `prices.csv, rows 2-41` |

A CSV file is read as text, not as a table of values: a question is answered from the few
chunks of rows that search finds. **Questions that need a total, an average or a count across
many rows will not work**, because no calculation is made and most rows are never shown to the
model.

A section is the path of headings above the passage, for example `report.docx, section
Annual report > Results`. A file with no headings is cited by its name alone, never as
"page 1". Other types (`.doc`, `.rtf` and so on) are refused with a clear message, as are files
over 20 MB and Word files that unpack to more than 200 MB. Pictures are not read, in any format.

## The evaluation harness

`uv run python -m eval.run` sends every question to a pipeline and scores the answers.

| Option | What it does |
| --- | --- |
| `--pipeline stub` (default) | Abstains on everything. Free. |
| `--pipeline naive` | The naive baseline. **Costs money**, so it needs `--yes`. |
| `--pipeline graph` | The pipeline as a graph. With no other option it only checks itself against the naive baseline, on all 197 questions. The measured rows with citations also need `--steps citation`, `--stage` and, for ten passages, `-k 10`. **Not runnable from a fresh clone:** it needs the documents and question vectors stored, and saved score files that are not in this repository. **Costs money**, so it needs `--yes`. |
| `--dry-run` | With a paid pipeline: prints the estimated cost, generates and judges nothing. For `naive` it pays to embed the questions, a small fraction of a cent. |
| `--limit 10` | Only 10 questions per dataset, spread evenly. Good for a cheap trial. |
| `--max-cost-usd 1.50` | Stops before spending more than this on answers (default 1.50). |
| `--pipeline oracle` | Cheats by reading the gold answers, so a correct harness must score it perfectly. |
| `--pipeline wrong-numbers`, `wrong-swap` | Deliberately wrong answers, used to check that the judge rejects them. |
| `--dataset golden`, `financebench`, `all` | Which questions to use (default: all). |
| `-k 5` | How many top chunks count for recall@k and MRR. |
| `--judge-dry-run` | Estimates the judge's cost. Sends nothing. |
| `--judge` | Grades answers with an LLM judge. **Costs money**, so it is off by default. |

**Question sets**, both in `eval/`:

- `golden_set_v0.json`: 47 questions over three public documents, 8 of them unanswerable (the system
  should abstain). The questions and their reference answers were drafted with AI assistance and
  reviewed by the author.
- `financebench_open_v0.json`: 150 questions about company filings, converted from the
  FinanceBench open sample. It is licensed **CC BY-NC 4.0, for non-commercial use only**, unlike
  the code (see [License](#license)).

The source PDFs are not in this repository. `eval/sources.md` has the links, licenses and
instructions for downloading them into `data/` (also ignored by git).

**Checks of the harness**, which show that the harness works, not that any pipeline is good:

| Check | Result |
| --- | --- |
| Stub pipeline | recall@5 0.000, abstains on 8 of 8 unanswerable questions |
| Oracle pipeline | recall@5 1.000, MRR 1.000 |
| First judge (`gpt-6-luna`, prompt `v1`) on correct answers | accepted 189 of 189 |
| First judge on answers with every number changed | rejected 153 of 154 (the one miss was a flaw in the test, not the judge) |
| First judge on answers swapped from other questions | rejected 189 of 189 |

The judge's prompt was revised afterwards (`v2`), and the revised judge, which graded the
[results](#results) above, was not put through these three checks. It was checked against a person's
labels instead, and fell short.

Finished answers and judge verdicts are saved in `eval/results/` (ignored by git), so
rerunning an unchanged setup costs nothing. The naive baseline cost about 84 cents for the
answers and roughly 5 to 11 cents for the judge. The judge's cost was reconstructed, because it
was not recorded for that run. Newer score files record it. Check your own OpenAI usage page
for the real figure.

## Project layout

```
src/common/    settings, shared types, database helper, tracing helper
src/ingestion/ the readers for each file type (formats.py), cleaning and the scanned-PDF check
               (parsers.py), the hidden-text scan (scan.py, pdf_text.py), chunking, embedding,
               the parse and embedding caches (cache.py), and the ingest command (ingest.py)
src/retrieval/ vector search
src/generation/ prompts, LLM wrapper, answers with citations, the output cleaning (sanitize.py),
               the naive pipeline
src/agent/     the pipeline as a graph (graph.py)
src/ask.py     ask one question:  uv run python -m src.ask --workspace eval-golden "..."
src/api/       the web app's API: uploads and their jobs (jobs.py), sessions, limits, spending caps
               and the clean-up (sessions.py), questions, delete and serving the page (app.py)
web/           the page, in React and TypeScript, built into files the API serves; its tests are
               in web/src/test/
docs/          the picture at the top of this file
LICENSE        the MIT License, and what it does not cover
migrations/    the database tables (Alembic), one numbered file per change
eval/          question sets, metrics, judge, answer cache, the run command, bakeoff.py (the parser
               comparison), ablation.md (the summary of every change)
eval/notes/    the rules, results and decisions behind that summary, one file per subject
eval/experiments/  what was measured and not kept: hybrid search, the reranker, the router, the
               answer verifier, parent/child chunks and two PDF parsers; src/ never imports it
tests/         the test suite
docker-compose.yml   Postgres with pgvector
```

## Known limits

The web app:

- **Answer quality on uploaded documents is not measured.** The scores above come from fixed
  questions about 87 PDFs, 84 of them company filings. Your files and questions may do better or
  worse.
- **A new tab starts a new session.** The session's token lives in one browser tab: it survives a
  reload, but the app opened in another tab knows nothing of it, and closing the tab loses the way
  back to the files. They are still deleted after 24 hours.
- **An upload is lost if the server restarts while it is being processed.** Uploads run inside the
  server, with no queue that outlives it. The file is marked as failed with the reason, and has to
  be uploaded again. It still counts as one of the session's five, and after a crash its pages and
  tokens stay counted too. Files already stored are not affected.
- **It is built for one machine.** The limit on new sessions counts the address that connects.
  Behind a proxy that would be the proxy's own, so a request that carries a forwarded address
  (`X-Forwarded-For`) is refused a session unless the proxy has been named: set the environment
  variable `FORWARDED_ALLOW_IPS` to the proxy's address where the server is started (not in `.env`),
  and have the proxy add the visitor's address to that header. `*` is not accepted. A public server
  would also need its own limit on the size of a request.

The pipeline and its measurements:

- The pipeline is the simplest one the measurements kept: vector search for the top 10
  passages, an answer with citations (prompt v2), the output cleaning, and "I don't know" when
  the evidence is weak. Reranking, keyword (hybrid) search and parent/child chunks were measured
  and dropped; answer verification ended without a result and query rewriting is on hold (see
  `eval/ablation.md`). Plain `pypdf` text, so tables lose their layout.
- Sometimes a PDF letter pair such as "ti" is dropped from the extracted text (a known `pypdf`
  limit): the cleaning step counts it. Over the 87 evaluation PDFs that was 616 characters in 5
  documents, and 589 of them are in one 10-K (0.07%). Hidden text, which the scan removes on purpose,
  is far more: 160,956 characters
  ([both counts](#what-reading-the-87-evaluation-pdfs-loses)). The other two parsers tried did not
  improve search enough to justify their cost
  (`eval/bakeoff.md`). What a second parser misses was measured on the 15 documents of the
  comparison only, not on all 87, on purpose: Docling would take about 15 hours for them.
- Scanned PDFs are rejected with a clear message: OCR is off. Single pages without text are not
  rejected and cannot be searched: 145 pages in the 87 evaluation PDFs with the scan on, 57 of them in
  one filing (`WALMART_2019_10K`, which has 155 pages) and 42 in another (`AMCOR_2020_10K`, 195).
  None of them holds an expected page of any answerable
  question, so the scores above do not depend on them, but a question about such a page could not be
  answered.
- Retrieval quality for Markdown, HTML, Word, plain text and CSV files is **not measured**: every
  evaluation document is a PDF, so those readers are covered by tests only.
- Hidden text in HTML is only partly handled. Text hidden with `display:none`, the `hidden`
  attribute, `aria-hidden`, a simple `<style>` rule, a zero font size, zero opacity or an
  off-screen position is dropped, but white text on a white background looks like any other
  text and is **not detected**: it is read as ordinary text.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge **failed its calibration against human labels**: on 50 answers labelled by one
  person it agreed on 41 for correctness and 35 for faithfulness, against pass marks of 43 and
  40. It is used anyway, the same for every row, so read correct and faithful as estimates. The one
  close decision that was to be checked by hand, keeping citations, was not checked.
- **There is no held-out question set.** The pipeline was chosen on the same 197 questions it is scored
  on, so its scores on new questions may be lower.
- **The golden results are weaker evidence than the FinanceBench results.** The golden questions and
  their reference answers were drafted with AI assistance and reviewed by the author, and the
  grading is done by the model judge above, whose calibration failed. So those scores lean on
  material a model produced and a model grades: the questions may suit what a model finds easy, and
  a mistake in a reference answer could go unnoticed. The FinanceBench questions and answers come
  from an outside source, though the same judge grades them. Read the two apart: "correct" went from
  37 to 39 of 39 on the golden set, and from 60 to 70 of 150 on FinanceBench. All 8 unanswerable
  questions are golden ones, so "8 of 8" has no outside support.
- **The judge is told that every reference answer was "written by a human expert".** That is not
  true of the golden set, so the judge may defer to those answers more than it should. How much this
  moves the scores was not measured. The wording was left unchanged deliberately: altering it would
  change the judge behind every published score.
- **The support score has no outside reference on either set.** Whether an answer is supported by
  its passages is one model's reading of another model's answer, and it is the weaker of the judge's
  two checks (35 of 50).
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
- The security limits, including the scan's unmeasured effect on answer accuracy and the
  superuser that bypasses row-level security, are listed under "Security limits" above.
- Under row-level security, the hybrid keyword search cannot use its text index: the policy acts
  as a barrier and the text-match operator `@@` is not leakproof, so the workspace's rows are
  filtered one by one. The product does not use keyword search (it belongs to the dropped hybrid
  row), so nothing shipped is affected.

## Decisions and changes of direction

What was tried, what was measured, and what was dropped. Unless a point says otherwise, the numbers
are in [`eval/ablation.md`](eval/ablation.md), which links to the notes on each change, and in
[`eval/bakeoff.md`](eval/bakeoff.md).

- **PDF parser: pypdf kept.** Three parsers were compared on 15 documents: pypdf, PyMuPDF4LLM and
  Docling. Neither of the other two found the right pages more often than pypdf (recall@5 0.778 for
  both, against 0.815, before the hidden-text scan was added; the gap is within the noise of 81
  questions). Docling was about 90 times slower and needed about 2.5 GB of memory. PyMuPDF4LLM did
  not match the right page for 7 of 90 evidence items and is AGPL-licensed. So pypdf stays. Docling
  and PyMuPDF4LLM are kept in an optional `bakeoff` dependency group, with their two parser classes
  in `eval/experiments/bakeoff_parsers.py`, so the comparison can be reproduced. Nothing under
  `src/` imports them, and a test checks that.
- **Word files: python-docx, not Docling.** Docling's Word support is built on python-docx. On a
  small test file, Docling needed about 9 times the download (39.8 MB against 4.35 MB), about 9
  times the memory (324 MB against 36 MB) and about 40 times the start-up time (5.5 to 7.9 s against
  0.16 s), and it loads torch. The raw figures of this check were not kept in the notes. python-docx
  plus a small reader of our own turns headings, lists and tables into text.
- **Cutting text along headings and tables: dropped for PDFs.** A chunker that starts a new chunk at
  every heading and keeps every table whole was tried on Docling's text. It scored 9.1 points lower
  than pypdf with fixed chunks (recall@5 0.724 against 0.815, before the hidden-text scan was
  added), mostly on the FinanceBench filings. It was tested once, as built, and only on Docling's
  text, because pypdf's plain text has no headings or tables to split on. The chunker stays in the
  code for Markdown, HTML and DOCX files, where the headings are explicit in the file.
- **Reading a document in batches of about 10 pages: not done.** The idea was to make early
  pages searchable while the rest of a document is still being processed. pypdf reads about 20
  pages a second, so there is nothing to gain. The web app does embed an upload about 10 pages at a
  time, to show progress, but the file becomes searchable only once all of it is stored.
- **Parent/child chunks: tested with the page as the parent.** The first idea tied the parent to a
  document's sections, which needed Docling's structure. Without Docling the parent is the PDF page
  and the children are small pieces of it: the search runs over the pieces and the model reads the
  whole page. It was tried on the 15 documents, with the decision rule written down and committed
  before the test ([row 4](eval/notes/baseline-and-parsing.md)), and dropped: recall@5 0.728 against
  0.815 for fixed chunks (before the hidden-text scan was added), with fixed chunks finding more of
  the right pages on 9 questions and parent/child on 1. Only one design was tried (250-token pieces,
  the page as the parent), so other piece sizes and bigger parents remain untested.
- **Embeddings are cached.** Each vector is saved right after the request that paid for it, under
  the workspace, the embedding model and a hash of the exact text, so a different model or another
  workspace never reuses it. On the 3 golden documents, before the hidden-text scan was added, the
  first run billed 89,340 tokens ($0.0018; about 88,100 today) and a second run, after deleting the
  documents, billed 0 and stored identical vectors.
- **No built-in database password.** The settings used to fall back to a default address with a
  well-known password. That was removed: the address must be set, or commands stop with a plain
  message.
- **How these decisions are made.** Each change is scored against the last kept row, on the same
  questions. Where a result could be argued either way, the rule for accepting it is written
  down before the test is run. What was dropped is recorded, not hidden.
- **One change was kept without a measured gain: the hidden-text scan.** Attack successes stayed at 2
  of 42 with it, and no attack in a document had succeeded without it. It was kept because it removes
  text a reader cannot see, and the checks that were run found no cost: no visible text lost, and
  search as good as before. Its effect on the accuracy of answers was never measured.

## License

**The code is under the MIT License** ([`LICENSE`](LICENSE)). These parts are not this project's own,
and keep their own terms:

| Part | Terms | What that means for you |
| --- | --- | --- |
| [`eval/financebench_open_v0.json`](eval/financebench_open_v0.json), and anything made from it, such as saved answers and score files | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | **Non-commercial use only,** with credit to its authors. To use this project commercially, leave this file out |
| The page's two fonts, Inter and Source Serif 4 | [SIL Open Font License 1.1](web/public/font-licenses.txt) | Their notices and license must go wherever the built page goes. The build puts them in it, and the app serves them at `/font-licenses.txt` |
| The packages built into the page, such as React and Radix | [Their own licenses](web/public/package-licenses.txt): MIT, ISC, Apache 2.0 and 0BSD | The same: the notices are in the built page, and served at `/package-licenses.txt` |
| `web/src/components/ui/` and `web/src/shadcn.css`, copied from [shadcn/ui](https://github.com/shadcn-ui/ui) | MIT, (c) 2023 shadcn | Keep that notice with them |
| The short passages quoted in [`eval/golden_set_v0.json`](eval/golden_set_v0.json) | Those of the three documents they come from | Credits and links are in [`eval/sources.md`](eval/sources.md) |
| The sample document, NIST AI 100-1 | A United States government publication | Not in this repository; you download it from NIST. NIST says such works are generally not under copyright in the United States, but may be elsewhere. NIST has not endorsed this project |

**FinanceBench** is by Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer and
Bertie Vidgen (Patronus AI): [paper](https://arxiv.org/abs/2311.11944),
[dataset](https://github.com/patronus-ai/financebench). It was converted to this project's format:
page numbers count from 1, ids and types were added, and the long evidence text was left out.

The scores in this file were measured partly on those questions. The app itself does not use them.
