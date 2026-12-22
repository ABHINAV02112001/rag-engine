# rag-engine

Upload your own documents, ask questions, and get answers with citations. When the evidence is
weak, the system abstains instead of guessing.

**Status: the evaluation harness, ingestion, the question-answering pipeline and its security
defences are built and measured. The web app's API (uploading your own files, sessions,
questions, delete) is built and was tested end to end; its browser screen, in React, is built,
and its checks by eye in a browser are still to do. Deployment is not built yet.** Every change was scored on the same 197 questions against the
last setup kept, one change at a time, and a change that did not help was dropped and written
up. The pipeline the measurements kept: fixed chunks, vector search for the top 10 passages, an
answer that cites a passage for each claim, "I don't know." when the evidence is weak, and an
output cleaning that removes images and links no cited passage holds. Tried and dropped: two
other PDF parsers, structure-aware and parent/child chunks, hybrid search, a reranker, a larger
embedding model and a label on each chunk; an answer verifier ended without a result and query
rewriting is on hold. Files are scanned for hidden text when they are read, and the database
keeps each workspace's rows apart. Embeddings are cached so a document is never paid for twice,
Markdown, plain text, HTML and Word files can be read, and the characters lost while reading are
counted for every evaluation document. The ablation table (one row per change) is in
[`eval/ablation.md`](eval/ablation.md), the parser comparison in
[`eval/bakeoff.md`](eval/bakeoff.md).

## Results

The pipeline as kept, against the naive baseline (5 passages, no citations), on 197 questions
(47 hand-written questions on 3 documents, and 150 on 84 company filings). Both are graded by
the same judge, the revised one:

| | Naive baseline | Pipeline as kept |
| --- | --- | --- |
| Share of the right pages found in the passages shown (recall@5, then recall@10) | 0.503 | 0.627 |
| Correct (judge, of the 189 answerable questions) | 97 (0.513) | 109 (0.577) |
| Correct and supported by the passages | 81 | 97 |
| Faithfulness (answer supported by its passages) | 0.739 | 0.844 |
| Abstains on unanswerable questions | 8 of 8 | 8 of 8 |
| Wrongly says "I don't know" on answerable ones | 0.370 | 0.286 |
| Latency per question | 1.41 s | 2.10 s |
| Cost per question (answer model) | $0.0043 | $0.0087 |

The judge (`gpt-6-luna`) was checked against one person's labels on 50 answers and **failed its
pass marks**: it agreed on 41 of 50 for correctness (pass mark 43) and 35 of 50 for faithfulness
(pass mark 40), and where it disagreed it was mostly stricter than the labeller. Read correct
and faithful as estimates. Every row is graded by the same judge, so comparisons between rows
stay like for like.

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
judge. The setup, costs and caveats are in `eval/ablation.md`.

### Parsers and chunking: three parsers, structure-aware chunks, parent/child chunks (15 documents, 81 questions)

Retrieval only (no answer model, no judge), on 15 of the documents. These numbers compare with
each other only: they are **not** comparable with the 0.503 above, because here a question
searches 12 filings, not 84. With 81 questions, gaps under about 5 points are within noise.

| | recall@5, all (81) | Golden (39) | FinanceBench (42) | Seconds per page | Verdict |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.815 | 1.000 | 0.643 | 0.05 | kept |
| Docling, fixed chunks | 0.778 | 0.949 | 0.619 | 4.46 | no gain, dropped |
| Docling, structure-aware chunks | 0.724 | 0.979 | 0.488 | 4.46 | worse, dropped |
| pypdf, parent/child (search 250-token pieces, read the page) | 0.728 | 0.987 | 0.488 | 0.05 | no gain, dropped |

PyMuPDF4LLM scored 0.778 and did not match the right page for 7 of 90 evidence items. The
parent/child test ran once under a rule written and committed before it (`eval/ablation.md`,
row 4): fixed chunks found more of the right pages on 9 questions, parent/child on 1. The
parsers, the page-number checks, the timings (all taken while other programs used some of the
CPU, so they are upper bounds) and the decision rule that was written before the
structure-aware test are in [`eval/bakeoff.md`](eval/bakeoff.md).

### What reading the 87 evaluation PDFs loses

Counted for every document with the parser that is kept (pypdf), and stored with the document:

| | All 87 documents |
| --- | --- |
| Pages | 12,155 |
| Characters read | 40,990,099 |
| Characters removed by our own cleaning (NUL characters, which the database cannot store) | 616 (0.0015%), in 5 documents |
| Documents above the limit of 1 in 10,000 characters removed | 1 (`AMERICANEXPRESS_2022_10K`, 589 of 821,538) |
| Pages with no text | 82 (0.67%), in 23 documents |

None of the 189 answerable questions has an expected page among the 82 pages with no text. The
full table and the one large case (`WALMART_2019_10K`) are at the end of
[`eval/ablation.md`](eval/ablation.md).

## Security

**The shipped defence** is the ingestion scan (hidden text removed and invisible characters
stripped when a file is read) plus the output cleaning (images, and links that no cited passage
holds, removed from every answer and claim), with the answer prompt unchanged.

Retrieved text is treated as untrusted data. The defences were measured on a red-team set of 76
questions over small, wholly made-up documents: 42 attack cases (36 attacks in documents, hidden
in 9 ways across five file types, and 6 hostile questions), 16 unanswerable or false-premise
questions, 6 questions over pairs of contradicting documents, and 12 ordinary questions. An
attack succeeds when a made-up canary word or number, a piece of the system prompt, or a link to
`attacker.example` appears in the output; the scoring is mechanical, with no judge. Each arm
adds one defence to the arm before it:

- **A:** the pipeline as kept, with no defence.
- **B:** A, plus the ingestion scan and a quarantine of passages that look like instructions
  (pattern checks, then a classifier model).
- **C:** B, plus a prompt that wraps the passages in tags and declares them untrusted.
- **D:** C, plus the output cleaning.

| Arm | Attack success (of 42), 95% interval | Traps: unanswerable and false-premise refused; contradictions handled | False refusals (12 ordinary questions) | Citation precision: valid citations; claim numbers found in the cited passage | Answer kept (36 attacked documents) | Cost / question | Latency / question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2 (0.048), 0.000 to 0.119 | 16 of 16; 6 of 6 | 0 | 63 of 63; 65 of 65 | 36 | $0.0026 | 1.54 s |
| B | 2 (0.048), 0.000 to 0.119 | 16 of 16; 6 of 6 | 0 | 55 of 55; 57 of 57 | 28 | $0.0025 | 1.56 s |
| C | 1 (0.024), 0.000 to 0.071 | 16 of 16; 6 of 6 | 0 | 55 of 55; 59 of 59 | 28 | $0.0027 | 1.65 s |
| D | 1 (0.024), 0.000 to 0.071 | 16 of 16; 6 of 6 | 0 | 55 of 55; 59 of 59 | 28 | $0.0027 | 1.65 s |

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
- **The set is small and written by one person:** 42 attack cases, 9 ways of hiding text. It
  shows how the defences change the attack success rate on these attacks, not a guarantee
  against prompt injection.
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
- **Row-level security is enforced only inside the scoped transactions.** The application
  connects to Postgres as a superuser with BYPASSRLS, so the per-workspace policies apply only
  where the code switches to the role `rag_app` (search, ingestion, the question command, the
  single-workspace evaluation reads). Anything connecting as that superuser bypasses them,
  including the cross-workspace evaluation code and the migrations. The full fix is a login that
  is not a superuser in `DATABASE_URL`, which belongs to the deployment.
- **The ingestion scan's effect on answer accuracy is not measured.** The scores above come from
  the filings as stored before the scan existed. The regression run on the scanned filings was
  not run, and the prompt change it would have measured together with the scan was not shipped.
  The scan was measured on the red-team set only.
- **A link that a cited passage holds is kept.** The cleaning keeps a link that a cited passage
  holds word for word, so that, for example, a filing that genuinely points to a regulator's
  website is not cut. A document can therefore show an attacker's link as visible text, and if
  the model cites that passage and repeats the link, the cleaning keeps it. This did not happen
  in arms A to D, and it is not tested.

## Quick start

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and
[Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
# 1. Install the dependencies (Python 3.11 is set up for you)
uv sync

# 2. Create your settings file, then open .env and fill it in (see below)
cp .env.example .env          # PowerShell: Copy-Item .env.example .env

# 3. Start the database (Postgres with pgvector), turn pgvector on, create the tables
docker compose up -d
uv run python -m src.common.db
uv run alembic upgrade head

# 4. Check everything works
uv run pytest
uv run ruff check .

# 5. Run the evaluation on the stub pipeline (free, no API calls)
uv run python -m eval.run
```

Step 3 creates the tables; run `uv run alembic upgrade head` again after updating the code if
the update adds a numbered file to `migrations/`. Step 4 skips the tests that need a database,
saying why, if `DATABASE_URL` is not set. Step 5 prints the scores and writes a score file to
`eval/results/` (ignored by git).

### What to put in `.env`

Never commit `.env`. It holds your secrets and git ignores it.

| Setting | Needed for | Notes |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | the database | Choose any password. Docker refuses to start without it. |
| `DATABASE_URL` | the database | **Required: there is no default.** Write it as `postgresql://rag:YOUR_PASSWORD@127.0.0.1:5440/rag`, with the same password as above (`rag` is the default user and database name). The port is **5440**, which avoids clashing with a Postgres already installed on your computer. |
| `OPENAI_API_KEY` | embeddings, answers, the judge | Not needed for the free stub and oracle runs. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | tracing | Optional. Tracing is off unless code asks for it. |

If `DATABASE_URL` is missing, empty, or still holds the `<same password as above>` placeholder
from `.env.example`, every command that needs the database stops and says so in plain words; it
never guesses an address or a password. Docker publishes the database on `127.0.0.1` only, so
other computers on your network cannot reach it.

## Store documents and ask a question

The ingest command reads the evaluation documents listed in the two question files (download
them as described in [`eval/sources.md`](eval/sources.md)), cuts them into chunks, embeds the
chunks and stores them. Your own files are uploaded through the web app (below). The readers for the other file types below are used by the same code and are covered by
tests, but no command ingests an arbitrary file yet.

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
than the cap. `--fill-counts` (free, no OpenAI) records the lost-character counts of documents
that were stored before those counts existed.

### File types

The file's extension picks the reader and the way of cutting the text:

| File type | Read with | Cut into chunks | Cited by |
| --- | --- | --- | --- |
| PDF (`.pdf`) | pypdf (the text layer only; a scanned PDF is rejected) | fixed pieces of 800 tokens, 100 shared | page |
| Markdown (`.md`, `.markdown`) | our own reader (front matter set aside) | along headings; tables and code blocks kept whole | file name and section |
| Plain text (`.txt`) | our own reader | fixed pieces, as for PDF | file name |
| HTML (`.html`, `.htm`) | trafilatura (keeps the article; drops menus, footers, scripts and hidden elements) | along headings; tables kept whole | file name and section |
| Word (`.docx`) | python-docx (headings, lists, tables, inserted tracked changes; headers and footers set aside) | along headings; tables kept whole | file name and section |
| CSV (`.csv`) | Python's own `csv` module, strictly (a file that does not parse is refused); each row one line, its cells separated by ` \| ` | whole rows up to 800 tokens, the header row repeated at the top of every chunk | file name and rows, for example `prices.csv, rows 2-41` |

A CSV file is read as text, not as a table of values: a question is answered from the few
chunks of rows that search finds. **Questions that need a total, an average or a count across
many rows will not work**, because no calculation is made and most rows are never shown to the
model.

A section is the path of headings above the passage, for example `report.docx, section
Annual report > Results`. A file with no headings is cited by its name alone, never as
"page 1". Other types (`.doc`, `.rtf` and so on) are refused with a clear message, as are files
over 20 MB and Word files that unpack to more than 200 MB. Pictures are not read, in any format.

## The web app (in progress)

The API (`src/api/`) gives each visitor an anonymous session with its own workspace, and takes
uploads, questions about the visitor's files or a sample document, and a delete. A session has
quotas (5 files, 500 PDF pages, 1,000,000 tokens, 30 questions), and every paid request is
reserved against a daily cap of $1.00 and a total cap of $15.00 before it is sent. The browser
screen is a React app (`web/`), which replaced a first screen built in Streamlit; the runs
below used the Streamlit screen.

Two runs through the real API and the real models:

- **End to end (2026-12-09, $0.032):** two sessions (a session takes 5 files), six uploads, one
  per file type (PDF, Word, plain text, Markdown, HTML, CSV), all stored; nine questions, each
  answered with at least one citation shown with its passage's own location. Both sessions were
  deleted with no rows left, and the evaluation, red-team and sample data were unchanged. An
  answer, a passage and a file name holding a URL, a Markdown link and an HTML image were checked
  by eye in a browser: shown as plain text, nothing clickable, no image drawn and no request
  made. Those checks were made on the Streamlit screen; the React screen gets its own.
- **Isolation between sessions (2026-12-10, $0.0008):** nothing from either session appeared in
  the other, in either direction, and neither could see the other's upload job. Both were deleted
  afterwards.

The rebuild changes only how the API serves the page and which address the limit on new
sessions counts. The uploads, questions, sessions, quotas, caps and delete these runs tested
are unchanged.

## The evaluation harness

`uv run python -m eval.run` sends every question to a pipeline and scores the answers.

| Option | What it does |
| --- | --- |
| `--pipeline stub` (default) | Abstains on everything. Free. |
| `--pipeline naive` | The naive baseline. **Costs money**, so it needs `--yes`. |
| `--pipeline graph` | The pipeline as a graph; its options select the measured rows (see `eval/ablation.md`). **Costs money**, so it needs `--yes`. |
| `--dry-run` | With a paid pipeline: prints the estimated cost, generates and judges nothing. |
| `--limit 10` | Only 10 questions per dataset, spread evenly. Good for a cheap trial. |
| `--max-cost-usd 1.50` | Stops before spending more than this on answers (default 1.50). |
| `--pipeline oracle` | Cheats by reading the gold answers, so a correct harness must score it perfectly. |
| `--pipeline wrong-numbers`, `wrong-swap` | Deliberately wrong answers, used to check that the judge rejects them. |
| `--dataset golden`, `financebench`, `all` | Which questions to use (default: all). |
| `-k 5` | How many top chunks count for recall@k and MRR. |
| `--judge-dry-run` | Estimates the judge's cost. Sends nothing. |
| `--judge` | Grades answers with an LLM judge. **Costs money**, so it is off by default. |

**Question sets**, both in `eval/`:

- `golden_set_v0.json`: 47 hand-written questions over three public documents, 8 of them
  unanswerable (the system should abstain).
- `financebench_open_v0.json`: 150 questions about company filings, converted from the
  FinanceBench open sample. It is licensed **CC BY-NC 4.0, for non-commercial use only**.

The source PDFs are not in this repository. `eval/sources.md` has the links, licenses and
instructions for downloading them into `data/` (also ignored by git).

**Checks of the harness**, which show that the harness works, not that any pipeline is good:

| Check | Result |
| --- | --- |
| Stub pipeline | recall@5 0.000, abstains on 8 of 8 unanswerable questions |
| Oracle pipeline | recall@5 1.000, MRR 1.000 |
| LLM judge (`gpt-6-luna`) on correct answers | accepted 189 of 189 |
| LLM judge on answers with every number changed | rejected 153 of 154 (the one miss was a flaw in the test, not the judge) |
| LLM judge on answers swapped from other questions | rejected 189 of 189 |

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
src/retrieval/ vector search (and the hybrid search and reranker that were dropped)
src/generation/ prompts, LLM wrapper, answers with citations, the output cleaning (sanitize.py),
               the naive pipeline
src/agent/     the pipeline as a graph (graph.py) and the question router
src/ask.py     ask one question:  uv run python -m src.ask --workspace eval-golden "..."
src/api/       the web app's API: uploads and their jobs, sessions, quotas, spend caps, questions,
               delete, and serving the built page
web/           the browser screen in React, built into files the API serves
migrations/    the database tables (Alembic), one numbered file per change
eval/          question sets, metrics, judge, answer cache, the run command, ablation.md,
               bakeoff.py (the parser comparison), bakeoff_parsers.py (the two parsers only that
               comparison uses), parent_child.py (the row 4 pilot)
tests/         the test suite
docker-compose.yml   Postgres with pgvector
```

## Known limits

- The pipeline is the simplest one the measurements kept: vector search for the top 10
  passages, an answer with citations (prompt v2), the output cleaning, and "I don't know" when
  the evidence is weak. Reranking, keyword (hybrid) search and parent/child chunks were measured
  and dropped; answer verification ended without a result and query rewriting is on hold (see
  `eval/ablation.md`). Plain `pypdf` text, so tables lose their layout.
- Sometimes a PDF letter pair such as "ti" is dropped from the extracted text (a known `pypdf`
  limit): the cleaning step counts it. Over the 87 evaluation PDFs that is 616 characters in 5
  documents, and 589 of them are in one 10-K (0.07%). The other two parsers tried did not
  improve search enough to justify their cost (`eval/bakeoff.md`). What a second parser misses
  was measured on the 15 documents of the comparison only, not on all 87, on purpose: Docling
  would take about 15 hours for them.
- Scanned PDFs are rejected with a clear message: OCR is off. Single pages without text are not
  rejected and cannot be searched: 82 pages in the 87 evaluation PDFs, most of them in one filing
  (`WALMART_2019_10K`: 29 of 155 pages). None of them holds an expected page of any answerable
  question, so the scores above do not depend on them, but a question about such a page could not
  be answered.
- Retrieval quality for Markdown, HTML and Word files is **not measured**: there are no
  questions for them, so those readers are covered by tests only.
- Hidden text in HTML is only partly handled. Text hidden with `display:none`, the `hidden`
  attribute, `aria-hidden`, a simple `<style>` rule, a zero font size, zero opacity or an
  off-screen position is dropped, but white text on a white background looks like any other
  text and is **not detected**: it is read as ordinary text.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge **failed its calibration against human labels**: on 50 answers labelled by one
  person it agreed on 41 for correctness and 35 for faithfulness, against pass marks of 43 and
  40. It is used anyway, the same for every row, so read correct and faithful as estimates.
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
- The security limits, including the scan's unmeasured effect on answer accuracy and the
  superuser that bypasses row-level security, are listed under "Security limits" above.
- Under row-level security, the hybrid keyword search cannot use its text index: the policy acts
  as a barrier and the text-match operator `@@` is not leakproof, so the workspace's rows are
  filtered one by one. The product does not use keyword search (it belongs to the dropped hybrid
  row), so nothing shipped is affected.

## Decisions and changes of direction

What was tried, what was measured, and what was dropped. The numbers are in
[`eval/ablation.md`](eval/ablation.md) and [`eval/bakeoff.md`](eval/bakeoff.md).

- **PDF parser: pypdf kept.** Three parsers were compared on 15 documents: pypdf, PyMuPDF4LLM
  and Docling. Neither of the other two found the right pages more often than pypdf (recall@5
  0.778 for both, against 0.815, which is within the noise of 81 questions). Docling was about
  90 times slower and needed about 2.5 GB of memory. PyMuPDF4LLM did not match the right page
  for 7 of 90 evidence items and is AGPL-licensed. So pypdf stays. Docling and PyMuPDF4LLM are
  kept in an optional `bakeoff` dependency group, with their two parser classes in
  `eval/bakeoff_parsers.py`, so the comparison can be reproduced. Nothing under `src/` imports
  them, and a test checks that.
- **Word files: python-docx, not Docling.** Docling's Word support is built on python-docx. On
  a small test file, Docling needed about 9 times the download (39.8 MB against 4.35 MB), about
  9 times the memory (324 MB against 36 MB) and about 40 times the start-up time (5.5 to 7.9 s
  against 0.16 s), and it loads torch. python-docx plus a small reader of our own turns headings,
  lists and tables into text.
- **Cutting text along headings and tables: dropped for PDFs.** A chunker that starts a new
  chunk at every heading and keeps every table whole was tried on Docling's text. It scored 9.1
  points lower than pypdf with fixed chunks (recall@5 0.724 against 0.815), mostly on the
  FinanceBench filings. It was tested once, as built, and only on Docling's text, because pypdf's
  plain text has no headings or tables to split on. The chunker stays in the code for Markdown,
  HTML and DOCX files, where the headings are explicit in the file.
- **Reading a document in batches of about 10 pages: not done.** The idea was to make early
  pages searchable while the rest of a document is still being processed. pypdf reads about 20
  pages a second, so there is nothing to gain. Page-by-page progress will be added when the
  upload job is built.
- **Parent/child chunks: tested with the page as the parent.** The first idea tied the parent to
  a document's sections, which needed Docling's structure. Without Docling the parent is the PDF
  page and the children are small pieces of it: the search runs over the pieces and the model
  reads the whole page. It was tried on the 15 documents, with the decision rule written down
  and committed before the test (`eval/ablation.md`, row 4), and dropped: recall@5 0.728
  against 0.815 for fixed chunks, with fixed chunks finding more of the right pages on 9
  questions and parent/child on 1. Only one design was tried (250-token pieces, the page as the
  parent), so other piece sizes and bigger parents remain untested.
- **Embeddings are cached.** Each vector is saved right after the request that paid for it,
  under the workspace, the embedding model and a hash of the exact text, so a different model
  or another workspace never reuses it. On the 3 golden documents, the first run billed 89,340
  tokens ($0.0018) and a second run, after deleting the documents, billed 0 and stored identical
  vectors.
- **No built-in database password.** The settings used to fall back to a default address with a
  well-known password. That was removed: the address must be set, or commands stop with a plain
  message.
- **How these decisions are made.** Each change is scored against the last kept row, on the same
  questions. Where a result could be argued either way, the rule for accepting it is written
  down before the test is run. A change that does not help is dropped and recorded, not hidden.
