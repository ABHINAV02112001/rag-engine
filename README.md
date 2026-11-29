# rag-engine

Upload your own documents, ask questions, and get answers with citations. When the evidence is
weak, the system abstains instead of guessing.

**Status: Phase 0 is done. There is no question-answering pipeline yet.** What exists is the
measuring stick: a database, two question sets, and an evaluation harness that scores any
pipeline. Phase 1 will build the first, deliberately naive, pipeline and score it with this
harness. Every later change is judged against those numbers.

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
| `OPENAI_API_KEY` | the LLM judge | Only needed with `--judge`. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | tracing | Optional. Tracing is off unless code asks for it. |

## The evaluation harness

`uv run python -m eval.run` sends every question to a pipeline and scores the answers.

| Option | What it does |
| --- | --- |
| `--pipeline stub` (default) | Abstains on everything. Free. |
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
| LLM judge on answers with every number changed | rejected 153 of 154 |
| LLM judge on answers swapped from other questions | rejected 189 of 189 |

A full judged run was estimated at roughly 1 to 6 cents with `gpt-6-luna`. Check your own
OpenAI usage page for the real figure.

## Project layout

```
src/common/    settings, shared types, database helper, tracing helper
src/ingestion/ src/retrieval/ src/agent/ src/generation/ src/api/   (empty until later phases)
eval/          question sets, metrics, judge, the run command, FinanceBench loader
tests/         the test suite
docker-compose.yml   Postgres with pgvector
```

## Known limits

- No retrieval or answering code yet. The harness has only been run on stand-in pipelines.
- The judge was checked on these cases only. It has not yet been compared against a person's
  labels on subtle answers, which is planned for a later phase.
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
