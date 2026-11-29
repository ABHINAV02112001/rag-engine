# rag-engine

Upload your own documents, ask questions, and get answers with citations. When the evidence is
weak, the system abstains instead of guessing.

**Status: Phase 1 is done.** There is a deliberately naive question-answering pipeline (fixed
chunks, vector search, one LLM call, "I don't know." when unsure), and it has been scored on
197 questions. Every later change is judged against those numbers, one change at a time.
The ablation table (one row per change) starts in [`eval/ablation.md`](eval/ablation.md).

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
src/ingestion/ read PDFs, split into chunks, embed, store
src/retrieval/ vector search       src/generation/ prompt, LLM wrapper, naive pipeline
src/ask.py     ask one question:  uv run python -m src.ask --workspace eval-golden "..."
src/agent/ src/api/   (empty until later phases)
eval/          question sets, metrics, judge, answer cache, the run command, ablation.md
tests/         the test suite
docker-compose.yml   Postgres with pgvector
```

## Known limits

- The pipeline is naive on purpose: no reranking, no keyword search, no query rewriting, no
  answer verification. Plain `pypdf` text, so tables lose their layout.
- Sometimes a PDF letter pair such as "ti" is dropped from the extracted text (a known `pypdf`
  limit), which can affect search. Parsing is a Phase 2 topic.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge was checked on these cases only. It has not yet been compared against a person's
  labels on subtle answers, which is planned for a later phase.
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
