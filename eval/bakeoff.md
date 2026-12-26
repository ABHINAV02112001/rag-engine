# Parser bake-off

Which parser should read the documents? pypdf, PyMuPDF4LLM and Docling each read the same 15 documents. Every parser's pages were cut into the same fixed 800-token chunks (100 overlap), embedded with `text-embedding-3-small`, and searched with the same questions. Only retrieval is scored: there is no answer model and no judge, so the parser is the only thing that differs between rows.

## Read this first

- **Scope.** The scores cover 15 documents and 89 questions (81 with a gold page; the 8 unanswerable ones have nothing to retrieve and are left out). They compare the parsers **with each other only**. They are not comparable with the 0.503 recall@5 of the naive baseline in `ablation.md`, which searched 84 filings at once (14,156 chunks); here a FinanceBench question searches only the 12 filings below.
- **Noise.** One question moves a score by about 1.2 points. **Gaps under about 5 points are within noise**: the question-by-question counts below show how few questions separate the parsers.
- **Licence.** `pymupdf4llm` and `pymupdf` are AGPL-3.0 (or a paid Artifex licence). They are installed only in the `bakeoff` dependency group. The app imports neither. Outside this comparison, one evaluation check imports `pymupdf`: line 3a of row 13 in `eval/redteam.py`, which uses it as a second reader.
- **Cost.** $0.0507 of embeddings in all runs together (cap $0.15); no other paid call.
- **Outcome.** Docling was not adopted, with fixed or with structure-aware chunks, and pypdf is still the parser. Where the text below says "for now", "next" or "possible follow-up", it was written before that was known, and no follow-up was run.

## Setup

| Part | Value |
| --- | --- |
| Code | commit `909e285`, with uncommitted changes |
| Run date | 2026-11-30 |
| Parsers | `pypdf 7.2.0`; `pymupdf4llm 0.2.4 (pymupdf 1.26.7)`; `docling 2.154.0 ocr=off tables=accurate` |
| Docling settings | OCR off, table model in accurate mode, 4 threads (its default), CPU only, no tuning |
| Docling batches | 25 pages at a time, to limit memory; 4 of 15 documents were parsed that way and the rest as whole documents (the first run, before batching existed). Each batch also converts the page before and the page after it and discards them, so a paragraph that runs across a batch boundary is joined as in a whole-document parse. Checked against whole-document parsing on `ULTABEAUTY_2023Q4_EARNINGS` (batches of 4), `lost-in-the-middle` (batches of 5), `nist-ai-rmf-1-0` (batches of 25): 74 of 74 pages byte-identical (text and header/footer text), with the same absolute page numbers |
| Chunking | fixed 800 tokens, 100 overlap (`cl100k_base`), for every parser |
| Search | vector search, exact cosine distance, top 5, one workspace per parser and dataset (golden documents apart from filings) |
| Metrics | recall@5 and MRR as in the main harness (`eval/metrics.py`), over answerable questions |
| Table questions | 30 of 81: golden questions of type `table_lookup`, and FinanceBench questions whose evidence page is at least 25% numbers (FinanceBench's own reference text, so no parser decides it). A heuristic, not a label |
| Machine | Windows 11 laptop, Intel Core i7-1355U (10 cores), 16 GB RAM, no GPU |
| Documents | `lost-in-the-middle`, `nist-ai-rmf-1-0`, `fed-mpr-2026-07`, `ULTABEAUTY_2023Q4_EARNINGS`, `MGMRESORTS_2022Q4_EARNINGS`, `AMCOR_2023Q4_EARNINGS`, `PEPSICO_2023Q1_EARNINGS`, `JOHNSON_JOHNSON_2023_8K_dated-2023-08-30`, `BESTBUY_2024Q2_10Q`, `Pfizer_2023Q2_10Q`, `3M_2023Q2_10Q`, `BESTBUY_2023_10K`, `ADOBE_2022_10K`, `AMD_2022_10K`, `AMERICANEXPRESS_2022_10K` |

## Retrieval

recall@5: the share of a question's gold pages found in the top 5 chunks from the right document, averaged over the questions. The number in brackets is how many questions are in the group.

| recall@5 | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf | 0.815 | 1.000 | 0.643 | 0.667 | 0.902 |
| pymupdf4llm | 0.778 | 0.923 | 0.643 | 0.667 | 0.843 |
| docling | 0.778 | 0.949 | 0.619 | 0.700 | 0.824 |

MRR: 1 divided by the rank of the first chunk that hits a gold page (0 if none is in the top 5), averaged.

| MRR | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf | 0.588 | 0.753 | 0.435 | 0.515 | 0.631 |
| pymupdf4llm | 0.607 | 0.760 | 0.465 | 0.565 | 0.632 |
| docling | 0.610 | 0.784 | 0.449 | 0.615 | 0.608 |

Questions with at least one gold page in the top 5:

| parser | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf | 66 of 81 | 39 of 39 | 27 of 42 | 20 of 30 | 46 of 51 |
| pymupdf4llm | 63 of 81 | 36 of 39 | 27 of 42 | 20 of 30 | 43 of 51 |
| docling | 63 of 81 | 37 of 39 | 26 of 42 | 21 of 30 | 42 of 51 |

### How much of the gap is noise

For each pair, the number of questions on which one parser found more of the gold pages than the other (recall@5 higher):

| pair (A vs B) | A better | B better | same |
| --- | --- | --- | --- |
| pypdf vs pymupdf4llm | 6 | 3 | 72 |
| pypdf vs docling | 6 | 3 | 72 |
| pymupdf4llm vs docling | 4 | 4 | 73 |

## Speed

Seconds per page on this laptop, one document at a time, one process. Docling's models were loaded before the first document, so loading is not in its times.

| parser | pages | total time | s/page (all pages) | mean of documents | std. deviation | fastest to slowest document |
| --- | --- | --- | --- | --- | --- | --- |
| pypdf | 972 | 53 s | 0.05 | 0.05 | 0.03 | 0.01 to 0.16 |
| pymupdf4llm | 972 | 351 s | 0.36 | 0.41 | 0.26 | 0.09 to 1.09 |
| docling | 972 | 1.2 h | 4.46 | 5.28 | 2.39 | 1.87 to 9.84 |

Memory: 3.85 GB free at the start, lowest 1.95 GB during the run (it stops below 1.5 GB).

Was the machine idle? Every parse was watched: each second, the CPU use of everything except the parser. A timing counts as disturbed if other programs used more than 5 points of the CPU on average or more than 30 at any second.

| parser | timed documents | disturbed | not measured | worst second (points) |
| --- | --- | --- | --- | --- |
| pypdf | 15 | 4 | 0 | 13.0 |
| pymupdf4llm | 15 | 0 | 0 | 18.0 |
| docling | 15 | 15 | 0 | 62.9 |

Memory while parsing: the most the parser's process held, and the least memory left free for other programs (GB). Measured on the documents parsed in the final runs; documents parsed in earlier runs have no memory record.

| parser | peak of the process (GB) | lowest free memory (GB) | documents measured |
| --- | --- | --- | --- |
| pypdf | n/a | n/a | 0 of 15 |
| pymupdf4llm | n/a | n/a | 0 of 15 |
| docling | 2.50 | 1.95 | 4 of 15 |

Seconds per page for every document, and for Docling the CPU use of other programs while it ran (average / highest second, in points of the whole CPU). The last column says whether Docling read the document in batches of pages.

| document | pages | pypdf s/page | pymupdf4llm s/page | docling s/page | Docling: other CPU (%) | Docling in batches |
| --- | --- | --- | --- | --- | --- | --- |
| `lost-in-the-middle` | 17 | 0.16 | 1.09 | 1.87 | 24.5 / 58.3 (disturbed) | no |
| `nist-ai-rmf-1-0` | 48 | 0.01 | 0.09 | 2.02 | 23.6 / 62.9 (disturbed) | no |
| `fed-mpr-2026-07` | 77 | 0.03 | 0.15 | 1.94 | 17.2 / 50.9 (disturbed) | no |
| `ULTABEAUTY_2023Q4_EARNINGS` | 9 | 0.07 | 0.34 | 6.21 | 6.8 / 16.8 (disturbed) | no |
| `MGMRESORTS_2022Q4_EARNINGS` | 15 | 0.05 | 0.31 | 6.52 | 23.0 / 47.8 (disturbed) | no |
| `AMCOR_2023Q4_EARNINGS` | 14 | 0.03 | 0.25 | 8.40 | 15.2 / 42.5 (disturbed) | no |
| `PEPSICO_2023Q1_EARNINGS` | 16 | 0.02 | 0.32 | 6.75 | 8.4 / 30.5 (disturbed) | no |
| `JOHNSON_JOHNSON_2023_8K_dated-2023-08-30` | 27 | 0.05 | 0.30 | 9.84 | 9.6 / 39.3 (disturbed) | no |
| `BESTBUY_2024Q2_10Q` | 30 | 0.04 | 0.68 | 6.32 | 17.3 / 52.3 (disturbed) | no |
| `Pfizer_2023Q2_10Q` | 72 | 0.08 | 0.81 | 7.90 | 23.3 / 59.1 (disturbed) | no |
| `3M_2023Q2_10Q` | 92 | 0.08 | 0.42 | 4.97 | 14.6 / 52.3 (disturbed) | no |
| `BESTBUY_2023_10K` | 75 | 0.03 | 0.51 | 5.75 | 7.3 / 41.0 (disturbed) | yes |
| `ADOBE_2022_10K` | 99 | 0.04 | 0.28 | 3.73 | 6.6 / 42.4 (disturbed) | yes |
| `AMD_2022_10K` | 121 | 0.07 | 0.28 | 3.03 | 5.8 / 50.8 (disturbed) | yes |
| `AMERICANEXPRESS_2022_10K` | 260 | 0.06 | 0.29 | 3.96 | 5.4 / 38.8 (disturbed) | yes |

Estimate for all 87 documents (12,155 pages) at each parser's measured speed, from the pages-weighted average, with the range from the fastest to the slowest document:

| parser | full parse (estimate) | range |
| --- | --- | --- |
| pypdf | 0.2 h | 0.0 h to 0.5 h |
| pymupdf4llm | 1.2 h | 0.3 h to 3.7 h |
| docling | 15.1 h | 6.3 h to 33.2 h |

## Text one parser lacks compared with another

Both directions, over the 15 documents. Words and numbers are compared ignoring order and layout (`5,363` counts as the words `5` and `363`); a cell is the characters of the words that the column parser has and the row parser does not, and that as a share of all the column parser's characters. A parser lacking text is not always worse: it may have dropped page headers, or the other parser may have repeated text.

| row lacks, compared with column | pypdf | pymupdf4llm | docling |
| --- | --- | --- | --- |
| **pypdf** lacks | - | 115,822 (4.4%) | 47,330 (1.9%) |
| **pymupdf4llm** lacks | 63,844 (2.5%) | - | 67,103 (2.6%) |
| **docling** lacks | 46,225 (1.8%) | 117,976 (4.5%) | - |

Part of Docling's gap is text it **left out on purpose** (page headers and footers, which it labels). Of each count above:

| parser | compared with | left out on purpose | really missing |
| --- | --- | --- | --- |
| docling | pypdf | 11,995 | 34,230 |
| docling | pymupdf4llm | 11,252 | 106,724 |

What our own cleaning removed (NUL characters) and pages with no text, per parser:

| parser | characters removed by cleaning | pages without text |
| --- | --- | --- |
| pypdf | 609 | 6 |
| pymupdf4llm | 0 | 11 |
| docling | 0 | 12 |

## Page-number check

Each evidence item in the answer keys names a PDF page. The check parses the document and finds the page whose text matches the evidence best (`eval/bakeoff.py`, `pages`). *Match*: the right page. *Shifted*: the neighbouring page. *Elsewhere*: another page. *Not found*: the evidence text is not on any page, which means the parser left it out.

| parser | documents with the PDF's page count | evidence items | match | shifted | elsewhere | not found |
| --- | --- | --- | --- | --- | --- | --- |
| pypdf | 15 of 15 | 90 | 90 | 0 | 0 | 0 |
| pymupdf4llm | 15 of 15 | 90 | 83 | 0 | 2 | 5 |
| docling | 15 of 15 | 90 | 87 | 1 | 1 | 1 |

## Known limitation: Docling files a paragraph under the page where it starts

When a paragraph runs across a page break, a whole-document Docling parse keeps it in one piece and puts all of it on the page where it starts. Its text for the next page is then missing the first lines of that page. pypdf and PyMuPDF4LLM read each PDF page on its own, so they attribute text by printed page.

How this was seen: the same documents were parsed in batches that cut the document at fixed pages, with no overlap, so a paragraph could not be joined across a cut. 8 of 74 pages then differed from the whole-document parse, always the two pages on either side of a cut, and nothing else. The text did not disappear: what the first page lost, the second gained (characters per page, whole-document parse to cut):

| document | pages | first page | second page | characters moved |
| --- | --- | --- | --- | --- |
| `lost-in-the-middle` | 5 / 6 | 4,002 to 3,377 | 2,643 to 3,269 | 625 |
| `lost-in-the-middle` | 10 / 11 | 3,648 to 3,356 | 3,991 to 4,284 | 292 |
| `lost-in-the-middle` | 15 / 16 | 3,179 to 2,924 | 2,120 to 2,376 | 255 |
| `nist-ai-rmf-1-0` | 25 / 26 | 1,375 to 1,257 | 2,543 to 2,662 | 118 |

Effect: evidence at the top of a page that continues a paragraph can be filed under the page before. Page-level recall is a little lower for Docling, and a citation can point one page early. It is a property of the whole-document parse, not of batching: batches that overlap by one page give the same text as the whole-document parse (see the Docling batches row above).

Possible follow-up if Docling wins: split each paragraph across the pages it covers, using the per-page character spans Docling records, and score that as a row of its own.

## Limits

- The 15 documents were chosen for variety, not at random, so the numbers do not describe all documents.
- Chunks are fixed-size for every parser. Docling's headings and whole tables are not used here: that is the next row (structure-aware chunks). This table measures only what the parser's text gives a fixed chunker.
- 81 questions: a parser that is better on a few questions looks the same as a parser that is better in general. See the question-by-question counts.
- Docling ran with its defaults (accurate tables, 4 threads). A faster setting may change both its speed and its text. That would be a separate measured row.
- Speeds are for one laptop on CPU, one document at a time.
## Next test and its decision rule (fixed before the test was run)

Docling's headings and whole tables only matter with a chunker that uses them, and the full Docling parse of the 87 documents takes about 15 hours. So before paying for it, one cheaper test: **structure-aware Docling** against **pypdf with fixed chunks**, on the same 15 documents and the same 81 answerable questions, scored in the same way (top 5, recall@5). It uses the Docling parses already saved, so nothing is parsed again. The structure-aware chunker splits on headings, keeps each table whole (a table over the size limit is split between rows, with its caption and header row repeated on each piece), and records the page numbers and the section path of every chunk.

**The rule, written before the test was run and not to be changed after seeing its results:**

1. Docling is adopted for the full parse only if **both** hold: (a) its recall@5 over all 81 questions is at least 5 points higher than pypdf's (0.815 above, so at least 0.865); and (b) its recall@5 on the golden set is not lower than pypdf's (1.000 above).
2. Otherwise row 2 of the ablation table is recorded as **"no gain, dropped"** and pypdf is kept for now.
3. MRR, the table questions on their own, speed and memory do not decide it. They are reported next to the verdict.

The test is run once. Chunker settings are not tuned on its results.

## Result of the structure-aware test

Run once, on 2026-11-30, with the code of commit `072ca84`. Docling's saved parses, cut by `chunk_structured`, against pypdf and Docling with fixed chunks, on the same 81 answerable questions. All three arms were searched with the same question vectors. The chunker was not changed after seeing any result, and small sections are not merged.

recall@5:

| arm | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.815 | 1.000 | 0.643 | 0.667 | 0.902 |
| Docling, fixed chunks | 0.778 | 0.949 | 0.619 | 0.700 | 0.824 |
| Docling, structure-aware chunks | 0.724 | 0.979 | 0.488 | 0.633 | 0.778 |

MRR:

| arm | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.588 | 0.753 | 0.435 | 0.515 | 0.631 |
| Docling, fixed chunks | 0.610 | 0.784 | 0.449 | 0.615 | 0.608 |
| Docling, structure-aware chunks | 0.598 | 0.861 | 0.353 | 0.501 | 0.654 |

Questions with at least one gold page in the top 5:

| arm | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 66 of 81 | 39 of 39 | 27 of 42 | 20 of 30 | 46 of 51 |
| Docling, fixed chunks | 63 of 81 | 37 of 39 | 26 of 42 | 21 of 30 | 42 of 51 |
| Docling, structure-aware chunks | 60 of 81 | 39 of 39 | 21 of 42 | 19 of 30 | 41 of 51 |

Question by question, how often the first arm found more of the gold pages than the second:

| pair (A vs B) | A better | B better | same |
| --- | --- | --- | --- |
| structure-aware Docling vs pypdf | 1 | 10 | 70 |
| structure-aware Docling vs docling | 4 | 10 | 67 |

**Decision rule applied, as written above:** overall recall@5 -9.1 points against pypdf (needs at least +5): no; golden recall@5 -2.1 points (needs at least 0): no. VERDICT: "no gain, dropped": pypdf is kept for now.

What was cut: 2,797 chunks from 15 documents (762,626 tokens; fixed chunks of the same documents are 1,084), 704 of them under 100 tokens, 607 tables (69 over the limit and cut between rows, 0 single rows cut by tokens), and 0 characters of the pages' text missing from the chunks.

Spend: $0.0153 of embeddings (cap $0.15).

What the test does and does not show: it measures this chunker as built (a new chunk at every heading, tables kept whole, no merging of small sections), once, on 15 documents and 81 questions. It does not measure other ways of cutting Docling's text.
