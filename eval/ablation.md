# Ablation table

One row per change. Every row uses the same 197 questions and the same judge, so the only
thing that differs between rows is the change named in the first column. The exceptions say so:
rows 2, 3 and 4 were tested on a smaller set and then dropped (see "Rows 2 and 3" and "Row 4"
below), and row 5 was scored on retrieval only, with no answer model and no judge, on all 197
questions (see "Result of row 5"). Row 6 was dropped on speed and memory from a timing run on 10
questions, and its recall was not measured (see "Result of row 6"). Row 7 was scored on
retrieval only, on all 197 questions, and dropped (see "Result of row 7").

## Summary

| Row | Change | recall@5 | MRR | Correct | Faithfulness | Abstains on unanswerable | Wrongly abstains | Latency / question | Cost / question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Naive baseline | Fixed chunks, vector search, one LLM call | 0.503 | 0.331 | 0.487 | 0.647 | 1.000 (8 of 8) | 0.370 | 1.41 s | $0.0043 |
| 2. Parser change | Docling instead of pypdf, same fixed chunks. **No gain, dropped**: tested on 15 documents and 81 questions, not the 197 (see below) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 3. Structure-aware chunks | Chunks split on headings, tables kept whole, on Docling's text. **Worse, dropped**: tested on 15 documents and 81 questions, not the 197 (see below) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 4. Parent/child chunks | Search small pieces of each page, read the whole page. **No gain, dropped**: pilot on 15 documents and 81 questions, not the 197 (design, rule and result below) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 5. Hybrid search | Vector list plus keyword list, merged by reciprocal rank fusion. **Worse, dropped**: scored on retrieval only (no answer model, no judge) on all 197 questions, so the answer columns are n/a; compared with the vector-only retrieval baseline, which has recall@5 0.503 and MRR 0.332 (rule and result in "Result of row 5") | 0.365 | 0.274 | n/a | n/a | n/a | n/a | 6.19 s (median search only; baseline 0.16 s) | $0 |
| 6. Reranker | BGE base cross-encoder reorders the top 30 vector candidates, top 5 kept. **Dropped on speed and memory**, from a timing run on 10 questions: median added latency 33.7 s against the 1.0 s limit, peak memory 2,355 MB against the 2,000 MB limit. **Recall and MRR were not measured** (see "Result of row 6") | not measured | not measured | n/a | n/a | n/a | n/a | +33.7 s (median, reranking step only) | $0 |
| 7. Embedding model | `text-embedding-3-large` shortened to 1536 numbers instead of `text-embedding-3-small`, same chunks. **Dropped**: scored on retrieval only (no answer model, no judge) on all 197 questions; recall@5 rose by 0.019 (95% interval -0.040 to +0.077) and two golden questions were lost, so all three conditions of the keep rule fail (rule and result in "Result of row 7") | 0.521 | 0.369 | n/a | n/a | n/a | n/a | 0.084 s (mean search only; baseline 0.143 s) | $0.0000043 to embed a question; $1.48 once for the chunks |

How to read the columns:

- **recall@5** is, for each answerable question, the share of its expected pages found in the
  top 5 chunks from the right document, averaged over the questions. A question with two
  expected pages and one found scores 0.5. The "at least one right page" counts below are a
  looser measure, so they do not equal recall@5 times the number of questions.
- **Correct** is the share of all 189 answerable questions the judge accepted. A wrong answer
  and an "I don't know" both count as not correct. Among the 119 answers the judge actually saw,
  77.3% were accepted.
- **Faithfulness** is the share of those 119 answers whose every claim is supported by the
  passages the model was shown. "I don't know" answers are not checked.
- **Wrongly abstains** is the share of answerable questions answered "I don't know".
- **Cost / question** is the answer model plus the question embedding. It does not include the
  judge (see "Cost" below).

## Row 1: naive baseline

### Setup

| Part | Value |
| --- | --- |
| Code | commit `d322878` (the score file records it, with no uncommitted changes). The `phase-1` tag will sit on a later commit that only adds judge-cost recording, which changes no score and no cache key |
| Run date | 2026-11-29 |
| Parsing | `pypdf` plain text per page. No layout, no tables |
| Chunking | fixed windows of 800 tokens with 100 tokens of overlap (`cl100k_base` tokenizer) |
| Embedding model | `text-embedding-3-small`, stored with every vector |
| Search | vector search only: exact cosine distance, top **k = 5**, filtered by workspace |
| Answer model | `gpt-6.1-terra`, reasoning effort `none`, at most 600 output tokens |
| Answer prompt | version `v1` (`ANSWER_PROMPT_VERSION`). Abstains with exactly "I don't know." |
| Calls per question | one embedding call and one answer call. No rewriting, reranking or verifier |
| Judge | `gpt-6-luna`, reasoning effort `none`. Correctness prompt `v1`, faithfulness prompt `f1` |
| Questions | 197: `golden` 47 (8 unanswerable) and `financebench` 150 |
| Corpus | `eval-golden`: 3 documents, 113 chunks, 89,340 tokens. `eval-financebench`: 84 filings, 14,156 chunks, 11,294,185 tokens |
| Score file | `eval/results/20261129T045027Z_golden+financebench_naive.json` (local, git-ignored) |

### Scores by dataset

| | Questions (answerable / unanswerable) | recall@5 | MRR | Correct | Faithfulness | Abstains on unanswerable | Wrongly abstains |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Total** | 197 (189 / 8) | 0.503 | 0.331 | 0.487 | 0.647 | 1.000 | 0.370 |
| golden | 47 (39 / 8) | 1.000 | 0.750 | 0.949 | 0.816 | 1.000 | 0.026 |
| financebench | 150 (150 / 0) | 0.373 | 0.222 | 0.367 | 0.568 | n/a | 0.460 |

### Scores by question type

| Type | n | recall@5 | MRR | Correct | Faithfulness | Wrongly abstains |
| --- | --- | --- | --- | --- | --- | --- |
| definition | 5 | 1.000 | 0.750 | 1.000 | 1.000 | 0.000 |
| table_lookup | 14 | 1.000 | 0.869 | 0.929 | 0.538 | 0.071 |
| single_fact | 132 | 0.508 | 0.297 | 0.515 | 0.655 | 0.341 |
| multi_section | 38 | 0.237 | 0.198 | 0.158 | 0.571 | 0.632 |
| unanswerable | 8 | n/a | n/a | n/a | n/a | abstained on 8 of 8 |

### What the numbers say

- **Retrieval is the bottleneck on FinanceBench.** The right filing was in the top 5 for
  132 of 150 questions, but at least one right page was in the top 5 for only 61. The system
  finds the company and then the wrong page or year. On the golden set, at least one right
  page was in the top 5 for all 39 answerable questions.
- **Most "I don't know" answers are honest.** The model abstained on 70 answerable questions,
  and the right page was in the retrieved passages for only 12 of them.
- **Multi-section questions mostly fail** (15.8% correct), as expected from one search for the
  top 5 passages.
- **Faithfulness is the weak spot.** Of 119 judged answers, 28 were correct but not supported
  by the passages (64 were correct and supported, 13 wrong but supported, 14 wrong and
  unsupported). The model may be answering from memory, or the judge may be strict. The judge
  has not been compared with human labels yet (planned for Phase 4), so treat faithfulness as a
  first reading.
- **Abstention works on unanswerable questions** (8 of 8), but the sample is small.

### Cost

| Part | Amount | How it was obtained |
| --- | --- | --- |
| Answers, 197 questions | $0.8427 ($0.0043 per question) | measured: tokens billed by OpenAI times the price per token |
| Question embeddings | under $0.001 | upper bound: even 50,000 tokens of questions would cost $0.001 at $0.02 per million |
| Judge (correctness and faithfulness) | about $0.05 to $0.11 for the 238 judge calls | reconstructed from prompt sizes. **Not measured** for this run: the harness did not record judge spend until the commit after this row |

Prices are those of OpenAI's pricing page on 2026-11-27. From the next run on, the score file
records the judge's billed tokens and dollars under `run.judge` and the combined total under
`run.spent_this_run_usd`.

Latency is the wall-clock time for the embedding, the search and the answer call, one question
at a time, from a laptop. It is a mean of 1.41 seconds, and does not include the judge.

### Limits of this row

- The answer model's replies are not strictly repeatable. The answers of this run are saved in
  an answer cache, so reruns of the same setup reproduce these numbers for free, on a machine
  that has the saved answers (they are git-ignored).
- Page numbers come from `pypdf`, and ligatures such as "ti" are sometimes dropped from the
  text. Parsing is a Phase 2 topic.
- The golden set has 47 questions, so its scores move in steps of about 2 points. FinanceBench
  has 150, so a difference of a few points between rows is within noise.
- The run used the answer keys as committed. None was changed or corrected afterwards.

### To reproduce

```bash
git checkout phase-1
docker compose up -d
uv run python -m eval.run --pipeline naive --dry-run        # free estimate first
uv run python -m eval.run --pipeline naive --yes --judge    # about $0.85 to $1.00 with an empty cache
```

The source documents must be downloaded and stored first (see `eval/sources.md`). Embedding
the filings is a one-time cost of about $0.23 (11,294,185 tokens at $0.02 per million), on top
of the $0.85 to $1.00 for the run.

## Rows 2 and 3: the parser and structure-aware chunks (15 documents)

These two rows were measured on a smaller test than the others, and for retrieval only. The
test uses 15 documents (3 from the golden set and 12 FinanceBench filings, 972 pages) and the 81
answerable questions that fall on them, out of the 197. There is no answer model and no judge,
so correctness and faithfulness were not measured. The scores are comparable with each other
only. They are **not** comparable with row 1: a question here searches 12 filings, not 84, which
is an easier search. Everything below, with the per-parser timings and the page-number checks,
is in [`bakeoff.md`](bakeoff.md).

| Arm (all searched with the same question vectors) | recall@5, all (81) | Golden (39) | FinanceBench (42) | MRR, all | Verdict |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks (the kept baseline) | 0.815 | 1.000 | 0.643 | 0.588 | kept |
| Row 2: Docling instead of pypdf, same fixed chunks | 0.778 | 0.949 | 0.619 | 0.610 | no gain, dropped |
| Row 3: structure-aware chunks on Docling's text | 0.724 | 0.979 | 0.488 | 0.598 | worse, dropped |

How each row was judged:

- **Row 2 (parser change): no gain, dropped.** Docling's recall@5 is 3.7 points below pypdf's,
  which is within the noise of 81 questions (pypdf found more of the gold pages on 6 questions,
  Docling on 3, and the other 72 were the same). It was also about 90 times slower (4.46 seconds
  a page against 0.05) and needed about 2.5 GB of memory with batching. A full parse of the 87
  documents would take roughly 15 hours. PyMuPDF4LLM, the third parser, scored the same recall@5
  as Docling (0.778), did not match the right page for 7 of 90 evidence items in the
  page-number check (for 5 of them the evidence text was not found at all), and is
  AGPL-licensed, so it was not adopted either.
- **Row 3 (structure-aware chunks): worse, dropped.** Against the row above it (Docling with
  fixed chunks) recall@5 fell 5.4 points (4 questions better, 10 worse). Against pypdf it fell
  9.1 points (1 question better, 10 worse). The rule was written and committed before the test:
  adopt Docling only if recall@5 over all 81 questions is at least 5 points above pypdf's and
  the golden set is not lower. Both conditions failed, so the verdict is "no gain, dropped".
- **What row 3 does not show.** It was run once, as built: a new chunk at every heading, tables
  kept whole, small sections not merged (704 of 2,797 chunks are under 100 tokens), and it was
  tested only on Docling's text, because pypdf's plain text has no headings or tables to split
  on. It does not measure other ways of cutting Docling's text. The chunker stays in the code
  for Markdown, HTML and DOCX files, where the structure is explicit.

Cost: $0.0507 of embeddings for the parser comparison and $0.0153 for the structure-aware test.
Parse time per page, recorded for the Phase 2 exit criterion: pypdf 0.05 seconds (0.01 to 0.16
by document), PyMuPDF4LLM 0.36, Docling 4.46 (every Docling timing was taken while other
programs used some of the CPU, so it is an upper bound; see `bakeoff.md`).

Later rows are compared with row 1 on the full 197 questions.

## Row 4: parent/child chunks (pilot design and decision rule, fixed before the pilot)

**Status: the pilot was run once; the result is at the end of this section. The design and the
rule were committed before the run and are unchanged: only this line and the result were added
after it.**

**The change.** Search small pieces, read whole pages. Every page of a PDF (pypdf's text) is a
*parent*. It is cut into *children* of about 250 tokens. Only the children are embedded and
searched. Once the best children are found, the model would read the pages they belong to, not
the pieces. Everything else is as in row 1: the same embedding model, vector search and one
answer call. The pilot tests retrieval only.

**How the children are cut.** Consecutive windows of 250 tokens inside one page. A child never
crosses a page and there is no overlap. If the last window of a page is under 50 tokens, it is
joined to the one before it (so a child has at most 299 tokens). A page under 250 tokens is one
child. A page with no text gives none. On the 15 pilot documents this gives 3,110 children
(706,330 tokens), against 1,014 fixed chunks (806,178 tokens: the fixed chunks overlap by 100).

**How the best 5 distinct pages are chosen.**

1. The question is embedded and the **25 closest children** are taken from the question's
   workspace (vector search, cosine distance). Golden questions search the golden documents
   and FinanceBench questions search the 12 filings, as in the bake-off.
2. The children are walked from the closest. The first time a (document, page) appears, that
   page becomes the next parent. Any later child of the same page is dropped, not counted
   again. The walk stops at **5 parents**.
3. If the 25 children cover fewer than 5 pages, fewer parents are used. The list is never
   padded.
4. A parent's rank (1 to 5) is the position of its best child among the distinct pages.

**Tokens handed to the model.** A parent is the text of its page, capped at **1,500 tokens**: a
longer page is cut to a window of whole children around its best child, so the matching text
stays in. With at most 5 parents, a question gets at most **7,500 tokens**. Today's 5 fixed
chunks are at most 4,000. On the 15 documents a page averages 730 tokens (90th percentile 1,114,
largest 2,415, and 2 of 967 pages are over the cap), so a typical question would get about
3,650 tokens, a little less than today's 3,975. The pilot reports the real context size of every
question.

**How recall@5 and MRR are counted on pages.** With the same functions as every other row
(`eval/metrics.py`). Each parent is one retrieved item with exactly one page.

- recall@5 is the share of the question's gold pages that are among the 5 parents' pages,
  averaged over the questions. Parents from another document never count.
- MRR is 1 divided by the rank (1 to 5) of the first parent whose page is a gold page, or 0 if
  none is, averaged over the questions.
- A fixed chunk can cover two pages and a parent covers one, so the two kinds of row are not
  counted over identical things. The pilot reports both, and the rule below uses recall@5.

**The pilot's test set.** The 15 documents and the 81 answerable questions of
[`bakeoff.md`](bakeoff.md), searched with the same question vectors as the pypdf fixed-chunk arm.
That arm is re-scored in the same run (0.815 over all questions and 1.000 on the golden set in
the bake-off), so the comparison is paired.

**The decision rule, written before the pilot is run:**

1. Proceed to the full 197-question run only if **both** hold: (a) recall@5 over all 81
   questions is **at least 0.865** (5 points above pypdf's 0.815), and (b) recall@5 on the
   golden set is **at least 0.974** (at most one lost page: 38 of 39 single-page questions).
2. Otherwise row 4 is recorded as **"no gain, dropped"** and pypdf with fixed chunks is kept.
3. MRR, the FinanceBench and table-versus-text splits, the context size and the cost do not
   decide it. They are reported next to the verdict.
4. The pilot is run once. The numbers 250, 25, 5 and 1,500 are not tuned after seeing its
   results. Passing only allows the full run, which needs its own approval.

**Cost.** The pilot embeds about 706,000 tokens of children and 2,000 of questions: about
$0.014, against a cap of $0.15, after a free dry run (`uv run python -m eval.parent_child`). If
it passes, the full run needs a schema change (a `parents` table and `chunks.parent_id`, as a
reversible migration), embedding the children of all 87 documents (about 10 million tokens, about
$0.20), and the 197-question answer and judge run (about $0.9 to $1.0): roughly $1.2 in total.

### Result of the pilot

Run once on 2026-11-30, with the 15 documents and 81 answerable questions of
[`bakeoff.md`](bakeoff.md), and both arms searched with the same question vectors. The design and
the rule above are exactly as committed (`e505cc1`). The code that runs the pilot was written
after that commit and adds nothing to the design.

recall@5:

| arm | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.815 | 1.000 | 0.643 | 0.667 | 0.902 |
| Parent/child (parent = page) | 0.728 | 0.987 | 0.488 | 0.667 | 0.765 |

MRR:

| arm | All (81) | Golden (39) | FinanceBench (42) | Table questions (30) | Text questions (51) |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.588 | 0.753 | 0.435 | 0.515 | 0.631 |
| Parent/child (parent = page) | 0.533 | 0.756 | 0.325 | 0.486 | 0.560 |

Questions with at least one gold page among the results: 66 of 81 for fixed chunks and 60 of 81
for parent/child (golden 39 of 39 for both, FinanceBench 27 against 21 of 42, table questions 20
against 20 of 30, text questions 46 against 40 of 51).

**The rule applied, as written above:** recall@5 over all questions 0.728 (needs at least 0.865):
no; golden recall@5 0.987 (needs at least 0.974): yes. VERDICT: "no gain, dropped": pypdf with
fixed chunks is kept.

Question by question, parent/child found more of the gold pages on 1 question, fixed chunks on
9, and the two were the same on 71. The nine where parent/child lost: `nist-03` (1.00 to 0.50),
`fb-01912` (1.00 to 0.50), and seven questions that fell from 1.00 to 0.00: `fb-01981`,
`fb-01902`, `fb-00724`, and `fb-00601`, `fb-00603`, `fb-00605`, `fb-00606`. Four of the nine are
on one 9-page document (`ULTABEAUTY_2023Q4_EARNINGS`). The one win is `fb-00476` (0.00 to 1.00).

Tokens handed to the model per question:

| arm | mean | 95th percentile | largest |
| --- | --- | --- | --- |
| pypdf, fixed chunks | 3,976 | 4,000 | 4,002 |
| Parent/child (parent = page) | 3,734 | 5,048 | 5,553 |

Every question found 5 distinct pages, and the largest context stayed well under the 7,500-token
cap. Spend: $0.0142 of embeddings (cap $0.15).

What the pilot does and does not show. It tested one design: 250-token children, the page as the
parent, the 25 closest children, 5 pages. It does not measure other piece sizes or a parent of
two or three pages. It also changed two things at once: the unit that is read (a page instead of
a chunk), and the overlap (fixed chunks overlap by 100 tokens, children do not). Both rows count
pages in the same way, but a fixed chunk can cover two pages and a parent covers one.

## Lost characters and pages without text (87 evaluation documents)

For each of the 87 documents behind the 197 questions (the 3 golden documents and 84 FinanceBench
filings), the reading step records three counts in the `documents` table: the characters the
parser returned (`characters_parsed`), the characters our own cleaning removed
(`characters_removed`), and the pages with no usable text (`pages_without_text`). All three come
from `pypdf` 7.2.0, the parser every row of this table uses. Recorded on 2026-11-30.

| Count | Total over the 87 documents |
| --- | --- |
| Pages | 12,155 |
| Characters read | 40,990,099 |
| Characters removed by our cleaning | 616 (0.0015%) |
| Documents where the cleaning removed anything | 5 |
| Documents above the flag limit (more than 1 in 10,000 characters removed) | 1 |
| Pages without text | 82 (0.67% of all pages), in 23 documents |

**What the cleaning removes.** Only NUL characters (character code 0), which Postgres cannot
store. Everything else the parser returns is kept as it is. Five documents lose any:

| Document | Removed | Characters read | Share |
| --- | --- | --- | --- |
| `AMERICANEXPRESS_2022_10K` | 589 | 821,538 | 0.072% (flagged) |
| `BESTBUY_2023_10K` | 12 | 302,696 | 0.004% |
| `BESTBUY_2024Q2_10Q` | 8 | 102,225 | 0.008% |
| `3M_2022_10K` | 5 | 926,170 | 0.001% |
| `AMD_2015_10K` | 2 | 760,937 | 0.000% |

The other 82 documents lose nothing. The one flagged document, `AMERICANEXPRESS_2022_10K`, is above
the limit of 1 in 10,000 characters. Each removed character stands where `pypdf` could not decode a
ligature, such as the "ti" in "effective", so the words around it lose those letters. The document
is stored and searched as it is. The effect of those 589 characters on retrieval was not measured.

**Pages without text.** A page counts as having no text when `pypdf` returns fewer than 20 visible
characters for it. A PDF is refused as a scan when more than half of its pages are like that, and
none of the 87 is close. The three highest shares are `WALMART_2019_10K` (29 of 155 pages, 18.7%),
`GENERALMILLS_2022_10K` (8 of 127, 6.3%) and `fed-mpr-2026-07` (4 of 77, 5.2%).

Known limit. `pypdf` returns no usable text for 29 of the 155 pages of `WALMART_2019_10K`: every
second page from page 90 to page 146. Text recognition (OCR) is off, so anything printed on those
pages cannot be found by search. What those pages hold is not known, because no second parser was
run on this filing. The same limit applies, in smaller measure, to the other 22 documents with
empty pages. It does not affect the scores in this table: none of the 189 answerable questions has
an expected page among the 82 pages without text (checked against the page numbers in both
question files). A question about text on such a page could not be answered.

**What a second parser misses.** The comparison of what each parser misses (see "Rows 2 and 3")
was run on the 15 bake-off documents only. It was not repeated on the other 72 documents, and
this is a decision, not a gap: Docling took 4.46 seconds per page in that comparison, so the 12,155
pages would take about 15 hours, and the choice of `pypdf` rests on the 15-document comparison.

## Better retrieval (rows 5 onward): decision rule and fixed settings, written before any run

Everything in this section was committed before any run of rows 5 onward. A row that departs
from it says so and why.

### The row to beat

Row 1 is the last kept row: rows 2, 3 and 4 were dropped, so the kept pipeline is still `pypdf`,
fixed chunks of 800 tokens with 100 shared, vector search, k = 5, answer prompt `v1`. On the 197
questions it scores recall@5 0.503, MRR 0.331, correct 0.487, faithfulness 0.647, abstains on
8 of 8 unanswerable questions, wrongly abstains on 0.370, with 1.41 s and $0.0043 per question.

Two checks were made on 2026-12-01 before any change:

- **Row 1 still reproduces.** A rerun from the saved answers and verdicts gave the same value in
  every field of all 197 questions (retrieved chunks, answer text, recall, MRR, correct,
  faithful, abstained, cost, latency) and spent $0. Saved answers also carry their retrieved
  chunks, so this checks the saved results, not today's search code; the retrieval-only run of
  the vector search in row 5 checks that on all 197 questions.
- **The answer model has not drifted.** 20 questions, chosen by a fixed rule before any result
  was seen (10 per question set, evenly spaced through each file: `--limit 10`), were answered
  and judged again from scratch for $0.0929. The judge's "correct" verdict was the same on all
  20 (12 of the 18 answerable correct, both times). The same 5 chunks came back for all 20; on
  one question (`fb-01488`) ranks 4 and 5 swapped, because a question embedding made again
  differs from the saved one by rounding. On one question (`fb-02419`) the model answered
  where it had said "I don't know"; the answer was judged incorrect, so "correct" did not change.

### The vector-only retrieval baseline (the arm rows 5 to 7 are compared with)

Row 1 stays the record of the paid run: answers, judge, cost and latency. Rows 5 to 7 are scored
on retrieval only, so their old arm is this run: row 1's vector search, re-scored with no answer
model and no judge, from question vectors that are now stored.

Row 1 did not keep its question vectors (each question was embedded, searched with, and thrown
away), so the 197 questions were embedded once more on 2026-12-01 and stored in the
`embedding_cache` table (workspace, embedding model and the SHA-256 of the question; no question
text). Every later arm searches with these same 197 vectors.

| Part | Value |
| --- | --- |
| Run date | 2026-12-01 |
| Code | `eval.run --pipeline naive --retrieval-only`, on commit `9d01f39` plus the uncommitted retrieval-only code that is committed with this note (the score file records `dirty: true`) |
| Search | as row 1: vector search only, exact cosine distance, k = 5, `text-embedding-3-small`, filtered by workspace |
| Question vectors | 197 embedded once: 6,464 tokens billed, $0.00012928 (cap $0.001). Stored: `eval-golden` 47, `eval-financebench` 150 |
| Score file | `eval/results/20261201T194232Z_golden+financebench_naive-retrieval-only.json` (local, git-ignored) |
| Database check | a fingerprint (row counts and a hash of every row) taken before and after: `documents` (162 rows) and `chunks` (23,365 rows) identical; only `embedding_cache` changed, from 0 to 197 rows |

The tolerance was fixed before the run: stop if recall@5 over the 189 answerable questions differs
from row 1 by more than 0.010, or if golden recall@5 is not 1.000. Neither happened.

| | recall@5 | MRR | recall@5, row 1 | MRR, row 1 |
| --- | --- | --- | --- | --- |
| All 197 (189 answerable) | 0.503 | 0.332 | 0.503 | 0.331 |
| golden (39 answerable) | 1.000 | 0.753 | 1.000 | 0.750 |
| financebench (150) | 0.373 | 0.222 | 0.373 | 0.222 |

recall@5 is the same as row 1 to the last digit (0.502646) overall and in both sets. MRR rose by
0.000441 overall (golden by 0.002137, FinanceBench unchanged). For 194 of the 197 questions the
top 5 are the same chunks in the same order. The other three differ because the new question
vectors differ from row 1's by rounding (as in the drift check above):

- `nist-02` (golden): the same 5 chunks; the chunks at ranks 3 and 4 swapped, so the first right
  page moved from rank 4 to rank 3 (reciprocal rank 0.25 to 0.33). Recall stays 1.0. This is the
  whole MRR change.
- `fb-01488`: the same 5 chunks in a different order. No right page either way (recall 0, reciprocal
  rank 0).
- `fb-00552`: the chunk at rank 5 changed (pages 62 to 63 of the same filing became pages 43 to 44).
  No right page either way.

A change to the test that checks this run: it first also checked MRR to three decimals. The stored
question vectors differ slightly from the ones the paid run used, so MRR moved from 0.331 to 0.332,
and the test failed. It was changed to the tolerance fixed before the run (recall@5 within 0.010 of
row 1, golden recall@5 equal to 1.000), with MRR printed but not checked. No number or result was
changed.

A second run without `--yes` found all 197 vectors stored, sent nothing to OpenAI, spent $0, and
gave the same top 5 for all 197 questions and the same scores.

### How every change is scored

- One change at a time, against the last kept row. Every setting that is not the change stays
  as in that row. k stays 5 in every row.
- **Retrieval first, and for free.** Each change is first scored on retrieval only (no answer
  model, no judge) on all 197 questions. Both arms use **the same stored question vectors**,
  embedded once, so the rounding of a second embedding (as in the drift check) cannot make a
  difference. A change that is dropped gets a retrieval-only row, as rows 2 to 4 did.
- **A paid run only for a kept change**, to record its full row: answers and judge, from an empty
  answer cache for the new setup, capped at $1.50.

### The keep rule

A change is kept only if all of these hold:

1. **recall@5 rises by at least 0.030** over the 189 answerable questions, against the last kept
   row;
2. **the gain is not noise:** a paired bootstrap over the same 189 questions (per-question
   recall@5 of the new arm minus the old, 10,000 resamples with replacement, seed 20261201) gives
   a 95% interval (2.5th to 97.5th percentile of the mean difference) that lies entirely above 0;
3. **golden recall@5 falls by at most one question** (0.026 on its 39 answerable questions);
4. **for the reranker only:** the median added latency is at most 1.0 s per question, and the
   process's peak memory is at most 2 GB.

After the paid run of a kept change: if "correct" or faithfulness falls by more than 0.05 against
row 1, the change is **not kept automatically**. The run stops for a decision, because the judge
has not yet been calibrated against human labels.

MRR, the scores by question type and by question set, and latency are reported for every row
but decide nothing.

### Row 5: hybrid search (fixed settings)

The change: vector search alone is replaced by vector search plus keyword search, merged.

| Setting | Value |
| --- | --- |
| Vector list | exact cosine distance, the top 30 chunks |
| Keyword list | Postgres full-text search, the top 30 chunks, ranked by `ts_rank_cd` |
| Text-search configuration | `english`, on the chunk text as stored (an index on the expression, no new column) |
| Keyword query | the question's words joined with **OR** (the default joins them with AND, which would match almost nothing on a long question). Built in the database from the question passed as a parameter: the question never becomes part of the SQL text |
| Filters | both lists: the question's workspace and the embedding model, as in every search |
| Merge | reciprocal rank fusion, score = sum over the two lists of 1 / (60 + rank), constant 60 |
| Final list | the top 5 by fused score; ties broken by chunk id, so results never shuffle |

Keyword search alone is also reported, as a diagnostic, not as a row.

How three of these settings are carried out, written before any row 5 run:

- **Ranking.** `ts_rank_cd` is used with Postgres's default normalisation (no normalisation
  argument is given), so a longer chunk is not penalised for its length.
- **Stop words.** The `english` configuration drops stop words (such as "the", "of", "what") from
  the question and from the chunk text. A question made only of stop words gives an empty query
  that matches nothing, and hybrid search then returns exactly what vector search returns.
- **The OR query.** The keyword query is `plainto_tsquery('english', question)`, which joins the
  question's words with `&` (AND), written out as text with every ` & ` replaced by ` | `
  (OR) and read back as a query. All of it is done inside Postgres, on the question passed as a
  parameter.

### Result of row 5: hybrid search, dropped

Run once, on 2026-12-01, on commit `2e70780` with a clean working tree, with the settings above
and none changed: lists of 30, constant 60, final top 5, `english`, OR query, `ts_rank_cd` with
default normalisation. It used the 197 question vectors stored for the vector-only baseline, so it
embedded nothing and spent $0. The baseline is the vector-only retrieval run recorded above
(`20261201T194232Z_golden+financebench_naive-retrieval-only.json`). Score file:
`eval/results/20261201T202933Z_golden+financebench_naive-hybrid-retrieval-only.json` (local,
git-ignored). Migration 0005 (the text index) was applied to the real database the same day: one
index of 15 MB, and the row fingerprints of `documents`, `chunks` and `embedding_cache` were
identical before and after.

recall@5 and MRR, vector-only baseline to hybrid:

| | recall@5 | MRR |
| --- | --- | --- |
| All 197 (189 answerable) | 0.503 to **0.365** | 0.332 to **0.274** |
| golden (39 answerable) | 1.000 to 0.949 | 0.753 to 0.829 |
| financebench (150) | 0.373 to 0.213 | 0.222 to 0.130 |

**The keep rule applied, as written above** (paired bootstrap over the 189 answerable questions,
10,000 resamples, seed 20261201):

| Condition | Result | |
| --- | --- | --- |
| recall@5 rises by at least 0.030 | it fell by 0.138 | fails |
| the 95% interval of the gain lies entirely above 0 | the interval is -0.196 to -0.085, entirely below 0 | fails |
| golden recall@5 falls by at most one question | it fell by two questions (`paper-13` and `nist-01`, both 1.00 to 0.00) | fails |
| reranker only: latency and memory | not applicable | |

**Verdict: worse, dropped.** All three conditions fail, so vector search alone is kept as the last
kept row. No "correct" or faithfulness measurement was made, because the rule stops a change at the
retrieval step.

Question by question, recall@5 was higher with hybrid search on 4 questions, lower on 33 (2
golden, 31 FinanceBench) and the same on 152. The four better ones are `fb-01319` (0.00 to 1.00),
`fb-00288` (0.00 to 1.00), `fb-00299` (0.00 to 1.00) and `fb-10420` (0.00 to 0.50). Reciprocal
rank was higher on 15 questions and lower on 53. MRR rose on the golden set (0.753 to 0.829)
even though two golden questions were lost, so for other golden questions the right page moved
up; MRR decides nothing.

**Keyword search alone, a diagnostic, not a row** (the top 5 of the keyword list, same
questions, scored the same way):

| | recall@5 | MRR |
| --- | --- | --- |
| All 197 (189 answerable) | 0.217 | 0.165 |
| golden | 0.923 | 0.727 |
| financebench | 0.033 | 0.019 |

Keyword search works on the golden set and almost never finds the right page on FinanceBench.

A spot check made after the run, not part of the rule: 30 FinanceBench questions, evenly spaced
through the file, were searched with the keyword list alone (top 30). Every question got 30 hits,
and the 30 came from a median of 17 different filings. The right filing was among them for 18 of
the 30 questions and the right page for 3. The questions are long (median 25 words), so the OR
query matches a large share of every filing.

**Search time** (reported, decides nothing): median 6.19 s per question for hybrid search against
0.16 s for vector search, mean 5.13 s against 0.14 s, on a laptop. The cause was not examined. A
likely one is that the index finds the matching chunks but ranking them still reads the text of
every chunk that matches, and an OR query of 25 words matches many.

**What this result does and does not show.** It tests one design, the one fixed above. It does not
test another keyword query (for example fewer words, or AND), another ranking, other list sizes or
another constant, and none of those was tried after seeing the result. Why the keyword list is weak
on FinanceBench is not established. Two likely causes are untested: `ts_rank_cd` gives a rare word
no more weight than a common one, and the 84 filings share most of their vocabulary. The code
(`src/retrieval/hybrid.py`, migration 0005 and `--retrieval hybrid`) stays in the repository and
is off by default.

### Row 6: reranker (fixed settings)

| Setting | Value |
| --- | --- |
| Model | BGE base cross-encoder (`BAAI/bge-reranker-base`), on the CPU |
| Candidates | the top 30 of the last kept retrieval |
| Kept | the top 5 by reranker score |
| Long chunks | the model reads at most 512 tokens and a chunk has up to 800, so each chunk is scored twice, on its first 512 and its last 512 tokens (question included in the limit), and keeps the higher score |
| Measured | added latency per question (median and slowest) and the process's peak memory |

How these settings are carried out, written before any row 6 run:

- **The model.** `BAAI/bge-reranker-base` at commit `2cfc18c9415c912f9d8155881c133215df768a70`,
  in 32-bit floats, read from the local Hugging Face cache and never downloaded by a run. The
  cached weights (1,112,206,140 bytes) have the same SHA-256 as Hugging Face's
  (`ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd`), checked on 2026-12-01.
- **Candidates.** The top 30 of plain vector search, because hybrid search (row 5) was dropped and
  vector search is the last kept retrieval. The stored question vectors are the ones every other
  retrieval-only run used. The comparison is with the vector-only retrieval baseline above.
- **The 512-token limit and the windows.** The limit covers the question, the passage window and
  the 4 special tokens a pair gets (`<s>` question `</s></s>` passage `</s>`), all counted with the
  model's own tokenizer, not the one that cut the chunks. A window therefore holds at most
  512 - 4 - (question tokens) passage tokens. For the 197 questions the question takes 10 to 173
  tokens (median 29), so a window holds 335 to 498 tokens (median 479). A chunk that fits in one
  window is scored once. A longer chunk is scored on its first window and on its last window, and
  keeps the higher of the two scores.
- **A known limit.** A chunk of 800 tokens of the chunker is often longer in the reranker's tokens.
  When it is longer than two windows, the tokens in the middle are never read: with a 12-token
  question, a chunk of 1,100 tokens leaves 108 unseen. The rule is not changed for this.
- **The score and the order.** The score is the model's raw output for a pair (not squashed to
  between 0 and 1). The 30 candidates are ordered by score, best first, and the top 5 are kept.
  Equal scores are ordered by the smaller chunk id.
- **Added latency.** The time of the reranking step alone, for each question: encoding the 30
  candidates, scoring every window and ordering. Vector search is not included. Questions are
  handled one at a time, on this laptop's CPU with torch's default of 10 threads, with whatever else
  the machine is doing. The median (which the keep rule uses), the slowest and the mean are
  reported. Loading the model is timed separately and is not part of the added latency.
- **Peak memory.** The peak working set of the whole evaluation process, read with `psutil` at the
  end of the run, so it includes the model, the libraries and the database driver. The limit
  "2 GB" means 2,000 MB (1 GB is 1,000 MB), the stricter reading.
- **What does not change a score.** Batches of 16 pairs, longest first to save padding. They affect
  speed and memory only.
- **Retrieval only.** Row 6 is first scored on retrieval only, for free, on all 197 questions. A
  paid run (answers and judge) exists only if the change is kept; a dropped change keeps its
  retrieval-only row, as rows 2 to 5 did.

### Result of row 6: reranker, dropped on speed and memory

The reranker was **dropped because it failed the two limits the keep rule sets for it**, measured
in a timing run on 10 questions. **Recall, MRR and the paired bootstrap were not measured**, so
this row has no retrieval score and no gain to report. This differs from rows 2 to 5, which each
kept a retrieval-only row.

The timing run was made once, on 2026-12-01, with the settings fixed above and none changed (code
commit `4e4534c`): `--retrieval rerank --limit 5`, which is 5 golden and 5 FinanceBench questions
spread evenly through each file, using the stored question vectors, so it embedded nothing and
cost $0. Its score file was deleted unread, so no retrieval score exists for it.

| Measure | Result | Limit in the keep rule | |
| --- | --- | --- | --- |
| Added latency per question, median | **33.7 s** (golden 32.8 to 36.5 s, FinanceBench 31.8 to 34.0 s) | 1.0 s | fails, 34 times over |
| Added latency per question, slowest | 36.5 s | none | |
| Added latency per question, mean | 33.7 s | none | |
| Peak memory of the evaluation process | **2,355 MB** (peak working set, read with `psutil`) | 2,000 MB | fails, 18% over |
| Model load | 8.7 s, once per run, not part of the added latency | none | |
| All 197 questions, extrapolated | about 111 minutes (197 questions at the median) | none | |

The keep rule needs every condition to hold, so a failure of either limit drops the change, whatever
the recall would have been. The other conditions (a recall@5 gain of at least 0.030, a bootstrap
interval above 0, golden recall falling by at most one question) were not evaluated.

What happened, and what this does not show:

- A first run on all 197 questions was started and **stopped after about an hour because the
  machine was running low on memory**, with no result saved (a retrieval-only run writes its score
  file only at the end). Its monitor saw a peak of 2,372 MB, in line with the timing run. The decision
  was then made **not to repeat it, because the rule had already failed on speed and memory**, and
  a recall figure could not change the verdict.
- The timing run was made **with other programs open**: before it, overall CPU load was 20 to 26%
  and 4.2 GB of 16.9 GB of memory was free, with the editor and git processes busy. That can
  make times somewhat worse, but not by a factor of 34, and the memory figure is the process's own.
  It is one run on 10 questions on one laptop, not a benchmark.
- **Faster or smaller variants were not tested**: fewer candidates than 30, a smaller reranking
  model, a graphics card, or a hosted reranking service. Nothing in this row says whether the
  reranker would improve recall, or that it could not meet the limits in another form. The row
  covers the one design fixed above, run on this laptop's CPU.
- The code (`src/retrieval/rerank.py` and `--retrieval rerank`) stays in the repository and is off
  by default. A check on three made-up sentences showed that it scores a relevant sentence above
  unrelated ones; that is a test that the code works, not a measure of retrieval quality.

### Row 7: embedding model (fixed settings)

`text-embedding-3-large` with its `dimensions` setting at 1536, against the model of the last
kept row (`text-embedding-3-small`, 1536). The chunks are the same; only the vectors change, and
the questions are embedded with the same model as the chunks they are compared with. 1536 fits
the existing columns and stays under pgvector's 2,000-dimension index limit.

How these settings are carried out, written before any row 7 run:

- **The two arms.** The baseline is the vector-only retrieval baseline above (`text-embedding-3-small`,
  1536, with its stored vectors, untouched). The change is `text-embedding-3-large` with the
  `dimensions` setting at 1536. Requests for the small model are not changed: no `dimensions`
  setting is sent, and its stored name stays `text-embedding-3-small`.
- **Stored name.** The large vectors are stored under the name `text-embedding-3-large@1536`, so
  the dimension setting is part of the name kept with every vector. The request sent to the API
  names the model `text-embedding-3-large` and sets `dimensions` to 1536. The model name that the
  API's response reports is recorded in the run's log, next to the date.
- **Same chunks.** The chunks already stored for the small model are re-embedded: their stored
  text, pages and section are copied into new rows, and the text is sent exactly as stored, with
  nothing added to it. Nothing is parsed or chunked again. Rows are only added: no existing row is
  updated or deleted, and the small model's rows must be identical before and after.
- **Scope.** Only the two evaluation workspaces: `eval-golden` (113 chunks, 89,340 tokens) and
  `eval-financebench` (14,156 chunks, 11,294,185 tokens), together 14,269 chunks and 11,383,525
  tokens. The workspaces of the parser bake-off and the parent/child pilot are not re-embedded.
- **Questions.** The 197 questions (6,464 tokens) are embedded once with the large model and
  stored under the large name, because a question is embedded with the same model as the chunks it
  is compared with. The baseline arm keeps its stored small-model question vectors.
- **Search.** Vector search only: exact cosine distance, top 5 (k stays 5), filtered by workspace
  and by embedding model, ties broken by chunk id. Both arms are scored on retrieval only, on all
  197 questions, and the arms are paired by question id (the chunk ids differ between the two
  models, the questions, documents and pages do not).
- **The keep rule.** The rule above, unchanged: recall@5 rises by at least 0.030 over the 189
  answerable questions against the vector-only retrieval baseline; the paired bootstrap (10,000
  resamples, seed 20261201) gives a 95% interval entirely above 0; and golden recall@5 falls by at
  most one question. The reranker condition does not apply. A paid run (answers and judge) exists
  only if the change is kept, and a dropped change keeps its retrieval-only row.
- **Price, read on 2026-12-01** from the Embedding table of OpenAI's pricing page: `text-embedding-3-large`
  $0.13 per million tokens and `text-embedding-3-small` $0.02 per million tokens (no batch price is
  listed for either). At those prices, embedding the chunks with the large model is estimated at
  $1.480 (golden $0.012, FinanceBench $1.468; the small model cost $0.228 for the same tokens), and
  the 197 questions at $0.0008.
- **Caps and stops.** A free dry run comes first, and it sends nothing. Then a pilot on the golden
  workspace, capped at $0.02, after which the run **stops for approval**. The pilot checks that
  every vector has exactly 1,536 finite numbers and a norm (the square root of the sum of their
  squares) within 0.01 of 1, that the billed tokens are within 1% of the stored token counts, and
  that the rows and the cache entries were written. Then the chunks, capped at $1.60 for the whole chunk step, saved after every request so
  that a stop loses nothing and a rerun sends only what is missing. Then the questions, capped at
  $0.005.
- **Costs that are reported but not part of the rule.** The embedding cost per question, the cost
  of re-embedding every stored document with the large model if the change is kept, and the extra
  storage. The rule gates on recall only.

### Result of row 7: embedding model, dropped

Run once, on 2026-12-01 (the score file's UTC stamp is 2026-12-02T01:21), on commit `905865c`
with a clean working tree, with the settings fixed above and none changed. The baseline is the
vector-only retrieval baseline above (`20261201T194232Z_golden+financebench_naive-retrieval-only.json`).
The large model's score file is
`eval/results/20261202T012155Z_golden+financebench_naive-text-embedding-3-large-1536-retrieval-only.json`
(local, git-ignored). Every question vector was already stored, so the scoring sent nothing to
OpenAI and cost $0.

How the vectors were made, and what was checked:

| Step | What | Tokens billed | Cost |
| --- | --- | --- | --- |
| Pilot | 113 golden chunks, then a stop for approval | 89,340 | $0.011614 |
| Chunks | 14,156 FinanceBench chunks, 660 seconds | 11,294,185 | $1.468244 |
| Questions | the 197 question vectors | 6,464 | $0.000840 |

Each step billed exactly the token counts stored with the chunks and questions. The API reported
the model name `text-embedding-3-large`. All 14,269 chunk vectors and the 197 question vectors have
1,536 finite numbers, with lengths between 0.9993 and 1.0007. Every large row is identical to its
small-model twin in text, pages, section and token count (checked across all 84 FinanceBench
filings and the 3 golden documents). The small model's rows were identical before and after every
step, compared by a hash of each row.

recall@5 and MRR, the small model (the baseline) to the large model:

| | recall@5 | MRR |
| --- | --- | --- |
| All 197 (189 answerable) | 0.503 to **0.521** | 0.332 to **0.369** |
| golden (39 answerable) | 1.000 to 0.949 | 0.753 to 0.818 |
| financebench (150) | 0.373 to 0.410 | 0.222 to 0.252 |
| multi_section (38) | 0.237 to 0.329 | 0.198 to 0.267 |

The other question types did not move in recall@5 (single_fact 0.508, table_lookup 1.000,
definition 1.000). Question by question, recall@5 was higher with the large model on 23 questions
(all FinanceBench), lower on 17 (2 golden and 15 FinanceBench) and the same on 149. Reciprocal rank
was higher on 42 and lower on 39. The two golden questions that were lost are `nist-01` and
`nist-10`, both from `nist-ai-rmf-1-0`, and both went from 1.00 to 0.00.

**The keep rule applied, as written above** (paired bootstrap over the 189 answerable questions,
10,000 resamples, seed 20261201; the reranker condition does not apply):

| Condition | Result | |
| --- | --- | --- |
| recall@5 rises by at least 0.030 | +0.0185 (0.5026 to 0.5212) | fails |
| the 95% interval of the gain lies entirely above 0 | -0.040 to +0.077, which includes 0 | fails |
| golden recall@5 falls by at most one question | it fell by two (`nist-01` and `nist-10`) | fails |

**Verdict: dropped. The small model stays.** All three conditions fail. No answer or judge run was
made, because the rule stops a change at the retrieval step.

**An observation that does not change the verdict.** For the multi-section questions recall@5 rose
from 0.237 to 0.329 (38 questions). The rule gates on recall over all 189 answerable questions,
and 38 questions cannot carry that on their own, so this is recorded as something seen, not as a
reason to keep the change. It was not tested further.

**Speed, not part of the rule.** A search took 0.084 s per question on average with the large model
against 0.143 s with the small one.

**Cost, not part of the rule.** The large model's chunk vectors cost $1.48 ($0.012 for the pilot
and $1.468 for the rest) and its question vectors $0.0008. Embedding one question costs about
$0.0000043 with it (32.8 tokens on average), against about $0.0000007 with the small model.
Embedding every stored document with it would cost about $2.00 against $0.31 with the small model.

**What stays in the database.** The large model's vectors are kept in the evaluation database but
are not used: 14,269 chunk rows beside the small model's, and 14,466 entries in the embedding cache.
Every search filters by embedding model, so none of them can be found by a search with the small
model, and the checks that count stored chunks count each model's rows separately.

**What this result does and does not show.** It covers one setting: the large model shortened to
1536 numbers, which is what fits the vector column. It does not test the large model at its full
width, other chunk sizes with it, or it combined with another change. The golden set has 39
answerable questions, so one question moves its recall by 0.026, and both lost questions come from
one document.

### Row 8: contextual enrichment

A short note per chunk, written from the neighbouring pages (not the whole document). It gets
its own fixed settings and cost cap in this file before any run.
