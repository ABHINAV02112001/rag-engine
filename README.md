# rag-engine

Upload your own documents, ask questions, and get answers with citations. When the evidence is
weak, the system abstains instead of guessing.

**Status: Phase 1 is done and Phase 2 (real ingestion) is under way.** There is a deliberately
naive question-answering pipeline (fixed chunks, vector search, one LLM call, "I don't know."
when unsure), and it has been scored on 197 questions. Every later change is judged against
those numbers, one change at a time, and a change that does not help is dropped and written
up. So far in Phase 2: three PDF parsers were compared and pypdf was kept, and structure-aware
chunks and parent/child chunks were tried and dropped (see [`eval/bakeoff.md`](eval/bakeoff.md)
and [`eval/ablation.md`](eval/ablation.md)). The ablation table (one row per change) is in
[`eval/ablation.md`](eval/ablation.md).

The work goes in phases, each one ending with measured rows in the ablation table: 0, the
evaluation harness; 1, the naive baseline; 2, real ingestion (parsing and chunking); 3, better
retrieval (keyword search and reranking); 4, an agent loop that checks its own answers; 5,
security hardening; 6, the web app with its upload job; 7, deployment.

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

## Quick start

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and
[Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
# 1. Install the dependencies (Python 3.11 is set up for you)
uv sync

# 2. Create your settings file, then open .env and fill it in (see below)
cp .env.example .env          # PowerShell: Copy-Item .env.example .env

# 3. Start the database (Postgres with pgvector) and turn pgvector on
docker compose up -d
uv run python -m src.common.db

# 4. Check everything works
uv run pytest
uv run ruff check .

# 5. Run the evaluation on the stub pipeline (free, no API calls)
uv run python -m eval.run
```

Step 5 prints the scores and writes a score file to `eval/results/` (ignored by git).

### What to put in `.env`

Never commit `.env`. It holds your secrets and git ignores it.

| Setting | Needed for | Notes |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | the database | Choose any password. Docker refuses to start without it. |
| `DATABASE_URL` | the database | Use the same password. The port is **5440**, which avoids clashing with a Postgres already installed on your computer. |
| `OPENAI_API_KEY` | embeddings, answers, the judge | Not needed for the free stub and oracle runs. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | tracing | Optional. Tracing is off unless code asks for it. |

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
src/ingestion/ read PDFs (parsers, scanned-PDF check, parse cache), split into chunks, embed, store
src/retrieval/ vector search       src/generation/ prompt, LLM wrapper, naive pipeline
src/ask.py     ask one question:  uv run python -m src.ask --workspace eval-golden "..."
src/agent/ src/api/   (empty until later phases)
eval/          question sets, metrics, judge, answer cache, the run command, ablation.md,
               bakeoff.py (the parser comparison), parent_child.py (the row 4 pilot)
tests/         the test suite
docker-compose.yml   Postgres with pgvector
```

## Known limits

- The pipeline is naive on purpose: no reranking, no keyword search, no query rewriting, no
  answer verification. Plain `pypdf` text, so tables lose their layout.
- Sometimes a PDF letter pair such as "ti" is dropped from the extracted text (a known `pypdf`
  limit): the cleaning step counts it (589 characters in one 10-K, 0.07%). The other two parsers
  tried did not improve search enough to justify their cost (`eval/bakeoff.md`).
- Scanned PDFs are rejected with a clear message: OCR is off.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge was checked on these cases only. It has not yet been compared against a person's
  labels on subtle answers, which is planned for a later phase.
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.

## Decisions and changes of direction

What was tried, what was measured, and what was dropped. The numbers are in
[`eval/ablation.md`](eval/ablation.md) and [`eval/bakeoff.md`](eval/bakeoff.md).

- **PDF parser: pypdf kept.** Three parsers were compared on 15 documents: pypdf, PyMuPDF4LLM
  and Docling. Neither of the other two found the right pages more often than pypdf (recall@5
  0.778 for both, against 0.815, which is within the noise of 81 questions). Docling was about
  90 times slower and needed about 2.5 GB of memory. PyMuPDF4LLM did not match the right page
  for 7 of 90 evidence items and is AGPL-licensed. So pypdf stays. Docling and PyMuPDF4LLM are
  kept in an optional `bakeoff` dependency group, so the comparison can be reproduced, and
  nothing else imports them.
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
- **How these decisions are made.** Each change is scored against the last kept row, on the same
  questions. Where a result could be argued either way, the rule for accepting it is written
  down before the test is run. A change that does not help is dropped and recorded, not hidden.
