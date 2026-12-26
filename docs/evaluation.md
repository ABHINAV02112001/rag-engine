# Evaluation

This page covers running the tests and the evaluation, storing the evaluation documents, asking a
question from the command line, and how each file type is read.

## Check the code and run the evaluation

With the first five steps of [Build and run it](setup.md#build-and-run-it) done:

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
them as described in [`eval/sources.md`](../eval/sources.md)), cuts them into chunks, embeds the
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
