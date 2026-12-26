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

These numbers come with real limits: read [docs/limits.md](docs/limits.md) before relying on them.

That 109 is 39 of 39 on the clean set, whose questions over three public documents were drafted with
AI assistance and reviewed by the author, and 70 of 150 on long company filings, which are
deliberately the harder part. The filing questions come from an outside source, so the 70 of 150 is
the stronger evidence ([why](docs/limits.md#known-limits)).

**Status:** the web app is built and runs on your own machine. It is not deployed anywhere.

**License:** the code is MIT. The FinanceBench questions in `eval/` are not: they are for
non-commercial use only. See [License](#license).

## Results

On 197 questions, the shipped pipeline answered 109 of the 189 answerable ones correctly, against 97
for the naive baseline, and both said "I don't know" to all 8 that have no answer. Of the 135 answers
it gave, 26 were wrong (19%), about the same share as the baseline's 18%. With ten passages shown
instead of five, the share of the right pages that reached the model rose from 50.3% to 62.7%. A
question now costs $0.0087 and takes 2.10 seconds, against $0.0043 and 1.41 seconds for the baseline.
The grading was done by a model that failed its own accuracy check, and both pipelines were measured
before hidden-text removal was added.

The full table, what it does not show, and how it was measured are in
[docs/results.md](docs/results.md).

## Security

Hidden text is removed when a file is read, and images and links that no cited passage holds are
removed from answers, but the model is not told that a document's text is untrusted, so nothing in
the prompt stops that text from being read as an instruction. Of 42 attacks, 2 succeeded with no
defence, and the system still correctly answered an ordinary question about all 36 of the attacked
documents; with every defence tested, 1 succeeded, but the system answered correctly for only 28 of the
36. No attack carried in a document succeeded in either case.
The app ships only two of those defences, the hidden-text scan and the output cleaning, and that
combination was not run as an arm of its own.

The measurements, and what they do not cover, are in [docs/security.md](docs/security.md).

## Build and run it

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for
you), [Docker Desktop](https://www.docker.com/products/docker-desktop/), running,
[Node.js](https://nodejs.org/) (a current release: at least 22.22.2, 24.15 or 26) and an OpenAI API
key.

1. **Get the project,** and go into its folder. Run every later command from there.

   ```bash
   git clone https://github.com/ABHINAV02112001/rag-engine.git
   cd rag-engine
   ```

2. **Install the Python packages.**

   ```bash
   uv sync
   ```

3. **Make your settings file,** then open `.env` and fill it in
   ([what goes in it](docs/setup.md#what-to-put-in-env)).

   ```bash
   cp .env.example .env          # PowerShell: Copy-Item .env.example .env
   ```

4. **Start the database.**

   ```bash
   docker compose up -d
   ```

5. **Prepare the database.**

   ```bash
   uv run python -m src.common.db
   uv run alembic upgrade head
   uv run python -m src.common.db set-web-password
   ```

6. **Build the page.**

   ```bash
   cd web
   npm ci
   npm run build
   cd ..
   ```

7. **Start the app,** then open <http://127.0.0.1:8000>. Ctrl+C stops it.

   ```bash
   uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```

Uploads and questions cost money on your OpenAI account: a question about a cent, a 48-page PDF
about a twentieth of a cent. The caps below stop the app before it spends more.

What each step does, every setting, and the optional sample document are in
[docs/setup.md](docs/setup.md).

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

## Known limits

- **About one answer in five is wrong,** and more than one in four on company filings (26 of 96).
- **The two support figures are not like for like.** The baseline was judged against 5 passages and
  the shipped pipeline against 10.
- **There is no held-out question set.** Every choice was made on the same 197 questions that give
  the scores.
- **The judge failed its own check.** It agreed with a person's labels on 41 of 50 answers for
  correctness (pass mark 43) and 35 of 50 for support (pass mark 40).
- **The 47 golden questions were drafted with AI assistance** and reviewed by the author, so 39 of 39
  on them is weaker evidence than 70 of 150 on the filings.
- **Answer quality on your own files is not measured,** and neither is search in anything but PDFs.
- **The effect of hidden-text removal on answer accuracy is not measured.**
- **Scanned PDFs are rejected,** because OCR is off, and tables in PDFs lose their layout.

The rest, with the reasons, are in [docs/limits.md](docs/limits.md).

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
docs/          the pages linked under "More detail", and the picture at the top of this file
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

## License

The code is under the [MIT License](LICENSE). The FinanceBench questions in `eval/` are not: they are
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use only, so the
repository as a whole is not fully MIT. Some of the scores in this file were measured on them; the app
itself does not use them. [`LICENSE`](LICENSE) credits the authors of FinanceBench and lists every
part that keeps its own terms.

## More detail

- [Build and run it](docs/setup.md): each step explained, the settings, and the sample document
- [Results](docs/results.md): every table, what they do not show, and the evaluation harness
- [Security](docs/security.md): the attacks, the defences, and what was not covered
- [Known limits](docs/limits.md): all of them, with the reasons
- [Decisions](docs/decisions.md): what was tried, kept and dropped
- [Evaluation](docs/evaluation.md): running the tests, storing documents, and file types
- [How it works](docs/how-it-works.md): how answers are shown and visitors kept apart
