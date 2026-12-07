# rag-engine

Upload your own documents, ask questions, and get answers with citations. When the evidence is
weak, the system abstains instead of guessing.

**Status: the evaluation harness, a deliberately naive question-answering pipeline and real
ingestion are built and measured. Better retrieval, answer checking, security hardening, the web
app (and with it uploading your own files) and deployment are not built yet.** The naive
pipeline (fixed chunks, vector search, one LLM call, "I don't know." when unsure) has been scored
on 197 questions. Every later change is judged against those numbers, one change at a time, and
a change that does not help is dropped and written up. In the ingestion phase, three PDF parsers
were compared and pypdf was kept, structure-aware chunks and parent/child chunks were tried and
dropped (see [`eval/bakeoff.md`](eval/bakeoff.md) and [`eval/ablation.md`](eval/ablation.md)),
embeddings are cached so a document is never paid for twice, Markdown, plain text, HTML and Word
files can be read, and the characters lost while reading are counted for every evaluation
document. The ablation table (one row per change) is in [`eval/ablation.md`](eval/ablation.md).

The work goes in phases, each one ending with measured rows in the ablation table. Built: 0, the
evaluation harness; 1, the naive baseline; 2, real ingestion (parsing, chunking, caches, five file
types). Not built yet: 3, better retrieval (keyword search and reranking); 4, an agent loop that
checks its own answers; 5, security hardening; 6, the web app with its upload job; 7,
deployment.

## Results so far

The naive baseline, scored by the evaluation harness on 197 questions (47 hand-written
questions on 3 documents, and 150 on 84 company filings):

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
Faithfulness is low, and the judge has not yet been compared with a person's labels, so read
it as a first estimate. The setup, costs and caveats are in `eval/ablation.md`.

### Phase 2: three parsers, structure-aware chunks, parent/child chunks (15 documents, 81 questions)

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
chunks and stores them. Uploading your own files is not possible yet: that comes with the web
app. The readers for the other file types below are used by the same code and are covered by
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

A section is the path of headings above the passage, for example `report.docx, section
Annual report > Results`. A file with no headings is cited by its name alone, never as
"page 1". Other types (`.doc`, `.rtf` and so on) are refused with a clear message, as are files
over 20 MB and Word files that unpack to more than 200 MB. Pictures are not read, in any format.

## The evaluation harness

`uv run python -m eval.run` sends every question to a pipeline and scores the answers.

| Option | What it does |
| --- | --- |
| `--pipeline stub` (default) | Abstains on everything. Free. |
| `--pipeline naive` | The Phase 1 pipeline. **Costs money**, so it needs `--yes`. |
| `--dry-run` | With `--pipeline naive`: prints the estimated cost, generates and judges nothing. |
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

**Scores measured so far**, which show that the harness works, not that any pipeline is good:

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
               (parsers.py), chunking, embedding, the parse and embedding caches (cache.py),
               and the ingest command (ingest.py)
src/retrieval/ vector search       src/generation/ prompt, LLM wrapper, naive pipeline
src/ask.py     ask one question:  uv run python -m src.ask --workspace eval-golden "..."
src/agent/ src/api/   (empty until later phases)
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
  attribute or `aria-hidden` is dropped, but white text on a white background looks like any
  other text and is **not detected**. Until a later security step adds a scan for it, such
  text would be read as ordinary text.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge is **not yet calibrated against human labels**. It was checked on the cases above
  only (it accepts correct answers, and rejects answers with changed numbers or swapped from
  other questions), not on subtle answers, so read faithfulness and correctness as first
  estimates.
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
- The ingestion scan's effect on answer accuracy is **not measured**. The scores above come
  from the filings as stored before the scan existed. The regression run on the scanned filings
  was not run, and the prompt change it would have measured together with the scan (prompt v3)
  was not shipped. The scan was measured on the red-team set only.
- Row-level security is enforced only inside the scoped transactions. The application connects to
  Postgres as a superuser with BYPASSRLS, so the per-workspace policies apply only where the code
  switches to the role `rag_app` (search, ingestion, the question command, the single-workspace
  evaluation reads). Anything connecting as that superuser bypasses them, including the
  cross-workspace evaluation code and the migrations. The full fix is a login that is not a
  superuser in `DATABASE_URL`, which belongs to the deployment step.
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
