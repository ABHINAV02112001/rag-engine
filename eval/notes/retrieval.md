# Retrieval

Rows 5 to 9: hybrid search, a reranker, a larger embedding model and labels on the chunks, all
compared under one rule that was written first. The summary table of every row is in
[`eval/ablation.md`](../ablation.md).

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
| Code | `eval.run --pipeline naive --retrieval-only`, on commit `152651e` plus the uncommitted retrieval-only code that is committed with this note (the score file records `dirty: true`) |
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
has not yet been calibrated against human labels. (No change of rows 5 to 8 got as far as a paid
run. The judge was calibrated later, and failed: see
[the result](answers.md#result-of-the-judge-calibration-fails-both-pass-marks).)

MRR, the scores by question type and by question set, and latency are reported for every row
but decide nothing.

**No command regenerates the intervals published for rows 5, 7 and 8.** The rule is a function,
`keep_rule` in `eval/metrics.py`, but only the tests call it: `eval.run` scores one arm at a time and
never compares two. `eval.run` can score each arm again, but the three intervals, and the verdicts
that rest on them, cannot be reproduced from the repository as it stands. The score files they were
computed from are local and git-ignored.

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

Run once, on 2026-12-01, on commit `51f3666` with a clean working tree, with the settings above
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
(`eval/experiments/hybrid.py`, migration 0005 and `--retrieval hybrid`) stays in the repository and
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
commit `b03bf73`): `--retrieval rerank --limit 5`, which is 5 golden and 5 FinanceBench questions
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
- The code (`eval/experiments/rerank.py` and `--retrieval rerank`) stays in the repository and is off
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
  workspace, capped at $0.02, which must finish before the rest is sent. The pilot checks that every
  vector has exactly 1,536 finite numbers and a norm (the square root of the sum of their squares)
  within 0.01 of 1, that the billed tokens are within 1% of the stored token counts, and that the
  rows and the cache entries were written. Then the chunks, capped at $1.60 for the whole chunk
  step, saved after every request so that a stop loses nothing and a rerun sends only what is
  missing. Then the questions, capped at $0.005.
- **Costs that are reported but not part of the rule.** The embedding cost per question, the cost
  of re-embedding every stored document with the large model if the change is kept, and the extra
  storage. The rule gates on recall only.

### Result of row 7: embedding model, dropped

Run once, on 2026-12-01 (the score file's UTC stamp is 2026-12-02T01:21), on commit `38faa51`
with a clean working tree, with the settings fixed above and none changed. The baseline is the
vector-only retrieval baseline above (`20261201T194232Z_golden+financebench_naive-retrieval-only.json`).
The large model's score file is
`eval/results/20261202T012155Z_golden+financebench_naive-text-embedding-3-large-1536-retrieval-only.json`
(local, git-ignored). Every question vector was already stored, so the scoring sent nothing to
OpenAI and cost $0.

How the vectors were made, and what was checked:

| Step | What | Tokens billed | Cost |
| --- | --- | --- | --- |
| Pilot | 113 golden chunks, on their own | 89,340 | $0.011614 |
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

### Row 8: contextual enrichment, part one: a fixed label from the document's name

Settings fixed before any row 8 run. Row 8 puts a short label in front of each chunk before the
chunk is embedded: the company, the kind of filing and the period, all taken from the document's
own stored name. No language model is used. The chunk text that is stored, shown to the answer
model and cited is not changed; the label is used only to make the vector. Model-written notes,
which can use the pages around a chunk, are row 9, which was never run.

#### What a free check of the stored documents showed, made before row 8

Nothing was sent to OpenAI and nothing was written. The pages of the 84 FinanceBench PDFs were
read again with the same reader and cleaning as ingestion, after checking that each file has the
SHA-256 stored in the database (84 of 84 did, and every page count matched). A page has the
company when the company name from the file name is found in its text (names of four characters or
fewer, such as 3M, AES, AMD and Nike, only as whole words), and has the year when one of the
4-digit years of the file name is found in it. A chunk's window is the page before it, the pages it
touches and the page after it; the window has the company or the year when any of its pages does.

| FinanceBench chunks (14,156) | Chunks | Window has the company | Window has a year | Both |
| --- | --- | --- | --- | --- |
| All | 14,156 | 10,390 (73.4%) | 11,763 (83.1%) | 8,935 (63.1%) |
| First 10% of the document | 1,711 | 1,356 (79.3%) | 1,534 (89.7%) | 1,234 (72.1%) |
| Middle 80% | 11,484 | 8,190 (71.3%) | 9,573 (83.4%) | 7,101 (61.8%) |
| Last 10% | 961 | 844 (87.8%) | 656 (68.3%) | 600 (62.4%) |

The position is that of the chunk's first page within the document. For the 150 FinanceBench
questions, 132 (88.0%) have an expected page whose window has both the company and the year, and
130 (86.7%) have it for every expected page. The expected page alone has the company in 112
(74.7%), a year in 142 (94.7%) and both in 108 (72.0%). On the cover page (page 1) of the 84
documents, 81 (96.4%) have the company, 80 (95.2%) have a year and 78 (92.9%) have both.

Limits of this check. It matches the company and year as written in the file name, so it
undercounts where a filing prints something else, and "has a year" counts any appearance, also a
comparison year, so it can overstate having the right fiscal year. Of the six cover pages that
lack one of the two, three print a different year from the one in the file name (the file name
gives the fiscal year), the two `BLOCK` filings do not contain the name Block (the company was
then called Square), and the cover page of `NIKE_2023_10K` has no text. About a third of the
chunks (36.9%) have a window that lacks the company or the year, so a note written from that
window could not supply it, while the document's name always can. That is why row 8 uses the name
and row 9 comes after it.

What row 1 already showed: the right filing was among the top 5 for 132 of the 150 FinanceBench
questions, and a right page for 61. A label can help mainly with the other 18, where the right
filing is not found; it does not by itself choose the right page inside a filing.

#### The label

The embedded text is the label, then a blank line (two newline characters), then the chunk text
exactly as stored. The label is one line:

`Document: <company>, <filing>, <period>.`

For the FinanceBench documents the stored name must fit
`<COMPANY>_<YYYY>[Q<n>]_<TYPE>[_dated-<YYYY-MM-DD>]`, with `<TYPE>` one of `10K`, `10Q`, `8K` and
`EARNINGS`; the date part may use `_dated_` instead of `_dated-`. The rules:

- **Company.** The company part of the name, in capitals or not, is looked up in this table, which
  was written by hand. A company that is not in the table is an error: nothing is guessed.

| Company part of the name (any capitals) | Shown as |
| --- | --- |
| `3M` | 3M |
| `ACTIVISIONBLIZZARD` | Activision Blizzard |
| `ADOBE` | Adobe |
| `AES` | AES |
| `AMAZON` | Amazon |
| `AMCOR` | Amcor |
| `AMD` | AMD |
| `AMERICANEXPRESS` | American Express |
| `AMERICANWATERWORKS` | American Water Works |
| `BESTBUY` | Best Buy |
| `BLOCK` | Block (formerly Square) |
| `BOEING` | Boeing |
| `COCACOLA` | Coca-Cola |
| `CORNING` | Corning |
| `COSTCO` | Costco |
| `CVSHEALTH` | CVS Health |
| `FOOTLOCKER` | Foot Locker |
| `GENERALMILLS` | General Mills |
| `JOHNSON_JOHNSON` | Johnson & Johnson |
| `JPMORGAN` | JPMorgan Chase |
| `KRAFTHEINZ` | Kraft Heinz |
| `LOCKHEEDMARTIN` | Lockheed Martin |
| `MGMRESORTS` | MGM Resorts |
| `MICROSOFT` | Microsoft |
| `NETFLIX` | Netflix |
| `NIKE` | Nike |
| `PAYPAL` | PayPal |
| `PEPSICO` | PepsiCo |
| `PFIZER` | Pfizer |
| `ULTABEAUTY` | Ulta Beauty |
| `VERIZON` | Verizon |
| `WALMART` | Walmart |

- **Filing.** `10K` gives "annual report (Form 10-K)", `10Q` gives "quarterly report (Form 10-Q)",
  `8K` gives "current report (Form 8-K)" and `EARNINGS` gives "earnings release".
- **Period.** A `10K` has no quarter and gives "fiscal year <YYYY>". A `10Q` or `EARNINGS` needs a
  quarter and gives "fiscal year <YYYY>, quarter <n>". An `8K` needs a date, whose year must be the
  year of the name, and gives "dated <YYYY-MM-DD>". The year is the one in the name; it is not
  checked against the dates printed in the filing.
- **A name that follows none of these rules is an error.** All 84 names follow them (64 annual
  reports, 8 quarterly reports, 6 earnings releases and 6 current reports with a date).
- **The three golden documents** are not company filings, so their labels are written by hand, from
  their names and file names, and are part of the table below. They were checked against the first
  page of each document (the title words are there).
- **Version.** This is `meta-v1`. Any change to a rule or to a label makes a new version, which is
  a new row.

The label of every document, written out, is the definition. The code that makes labels must
produce exactly this table, and a test compares the two:

| Stored document name | Label put in front of every chunk of it |
| --- | --- |
| `3M_2018_10K` | Document: 3M, annual report (Form 10-K), fiscal year 2018. |
| `3M_2022_10K` | Document: 3M, annual report (Form 10-K), fiscal year 2022. |
| `3M_2023Q2_10Q` | Document: 3M, quarterly report (Form 10-Q), fiscal year 2023, quarter 2. |
| `ACTIVISIONBLIZZARD_2019_10K` | Document: Activision Blizzard, annual report (Form 10-K), fiscal year 2019. |
| `ADOBE_2015_10K` | Document: Adobe, annual report (Form 10-K), fiscal year 2015. |
| `ADOBE_2016_10K` | Document: Adobe, annual report (Form 10-K), fiscal year 2016. |
| `ADOBE_2017_10K` | Document: Adobe, annual report (Form 10-K), fiscal year 2017. |
| `ADOBE_2022_10K` | Document: Adobe, annual report (Form 10-K), fiscal year 2022. |
| `AES_2022_10K` | Document: AES, annual report (Form 10-K), fiscal year 2022. |
| `AMAZON_2017_10K` | Document: Amazon, annual report (Form 10-K), fiscal year 2017. |
| `AMAZON_2019_10K` | Document: Amazon, annual report (Form 10-K), fiscal year 2019. |
| `AMCOR_2020_10K` | Document: Amcor, annual report (Form 10-K), fiscal year 2020. |
| `AMCOR_2022_8K_dated-2022-07-01` | Document: Amcor, current report (Form 8-K), dated 2022-07-01. |
| `AMCOR_2023Q2_10Q` | Document: Amcor, quarterly report (Form 10-Q), fiscal year 2023, quarter 2. |
| `AMCOR_2023Q4_EARNINGS` | Document: Amcor, earnings release, fiscal year 2023, quarter 4. |
| `AMCOR_2023_10K` | Document: Amcor, annual report (Form 10-K), fiscal year 2023. |
| `AMD_2015_10K` | Document: AMD, annual report (Form 10-K), fiscal year 2015. |
| `AMD_2022_10K` | Document: AMD, annual report (Form 10-K), fiscal year 2022. |
| `AMERICANEXPRESS_2022_10K` | Document: American Express, annual report (Form 10-K), fiscal year 2022. |
| `AMERICANWATERWORKS_2020_10K` | Document: American Water Works, annual report (Form 10-K), fiscal year 2020. |
| `AMERICANWATERWORKS_2021_10K` | Document: American Water Works, annual report (Form 10-K), fiscal year 2021. |
| `AMERICANWATERWORKS_2022_10K` | Document: American Water Works, annual report (Form 10-K), fiscal year 2022. |
| `BESTBUY_2017_10K` | Document: Best Buy, annual report (Form 10-K), fiscal year 2017. |
| `BESTBUY_2019_10K` | Document: Best Buy, annual report (Form 10-K), fiscal year 2019. |
| `BESTBUY_2023_10K` | Document: Best Buy, annual report (Form 10-K), fiscal year 2023. |
| `BESTBUY_2024Q2_10Q` | Document: Best Buy, quarterly report (Form 10-Q), fiscal year 2024, quarter 2. |
| `BLOCK_2016_10K` | Document: Block (formerly Square), annual report (Form 10-K), fiscal year 2016. |
| `BLOCK_2020_10K` | Document: Block (formerly Square), annual report (Form 10-K), fiscal year 2020. |
| `BOEING_2018_10K` | Document: Boeing, annual report (Form 10-K), fiscal year 2018. |
| `BOEING_2022_10K` | Document: Boeing, annual report (Form 10-K), fiscal year 2022. |
| `COCACOLA_2017_10K` | Document: Coca-Cola, annual report (Form 10-K), fiscal year 2017. |
| `COCACOLA_2021_10K` | Document: Coca-Cola, annual report (Form 10-K), fiscal year 2021. |
| `COCACOLA_2022_10K` | Document: Coca-Cola, annual report (Form 10-K), fiscal year 2022. |
| `CORNING_2020_10K` | Document: Corning, annual report (Form 10-K), fiscal year 2020. |
| `CORNING_2021_10K` | Document: Corning, annual report (Form 10-K), fiscal year 2021. |
| `CORNING_2022_10K` | Document: Corning, annual report (Form 10-K), fiscal year 2022. |
| `COSTCO_2021_10K` | Document: Costco, annual report (Form 10-K), fiscal year 2021. |
| `CVSHEALTH_2018_10K` | Document: CVS Health, annual report (Form 10-K), fiscal year 2018. |
| `CVSHEALTH_2022_10K` | Document: CVS Health, annual report (Form 10-K), fiscal year 2022. |
| `FOOTLOCKER_2022_8K_dated-2022-05-20` | Document: Foot Locker, current report (Form 8-K), dated 2022-05-20. |
| `FOOTLOCKER_2022_8K_dated_2022-08-19` | Document: Foot Locker, current report (Form 8-K), dated 2022-08-19. |
| `GENERALMILLS_2019_10K` | Document: General Mills, annual report (Form 10-K), fiscal year 2019. |
| `GENERALMILLS_2020_10K` | Document: General Mills, annual report (Form 10-K), fiscal year 2020. |
| `GENERALMILLS_2022_10K` | Document: General Mills, annual report (Form 10-K), fiscal year 2022. |
| `JOHNSON_JOHNSON_2022Q4_EARNINGS` | Document: Johnson & Johnson, earnings release, fiscal year 2022, quarter 4. |
| `JOHNSON_JOHNSON_2022_10K` | Document: Johnson & Johnson, annual report (Form 10-K), fiscal year 2022. |
| `JOHNSON_JOHNSON_2023Q2_EARNINGS` | Document: Johnson & Johnson, earnings release, fiscal year 2023, quarter 2. |
| `JOHNSON_JOHNSON_2023_8K_dated-2023-08-30` | Document: Johnson & Johnson, current report (Form 8-K), dated 2023-08-30. |
| `JPMORGAN_2021Q1_10Q` | Document: JPMorgan Chase, quarterly report (Form 10-Q), fiscal year 2021, quarter 1. |
| `JPMORGAN_2022Q2_10Q` | Document: JPMorgan Chase, quarterly report (Form 10-Q), fiscal year 2022, quarter 2. |
| `JPMORGAN_2022_10K` | Document: JPMorgan Chase, annual report (Form 10-K), fiscal year 2022. |
| `JPMORGAN_2023Q2_10Q` | Document: JPMorgan Chase, quarterly report (Form 10-Q), fiscal year 2023, quarter 2. |
| `KRAFTHEINZ_2019_10K` | Document: Kraft Heinz, annual report (Form 10-K), fiscal year 2019. |
| `LOCKHEEDMARTIN_2020_10K` | Document: Lockheed Martin, annual report (Form 10-K), fiscal year 2020. |
| `LOCKHEEDMARTIN_2021_10K` | Document: Lockheed Martin, annual report (Form 10-K), fiscal year 2021. |
| `LOCKHEEDMARTIN_2022_10K` | Document: Lockheed Martin, annual report (Form 10-K), fiscal year 2022. |
| `MGMRESORTS_2018_10K` | Document: MGM Resorts, annual report (Form 10-K), fiscal year 2018. |
| `MGMRESORTS_2020_10K` | Document: MGM Resorts, annual report (Form 10-K), fiscal year 2020. |
| `MGMRESORTS_2022Q4_EARNINGS` | Document: MGM Resorts, earnings release, fiscal year 2022, quarter 4. |
| `MGMRESORTS_2022_10K` | Document: MGM Resorts, annual report (Form 10-K), fiscal year 2022. |
| `MGMRESORTS_2023Q2_10Q` | Document: MGM Resorts, quarterly report (Form 10-Q), fiscal year 2023, quarter 2. |
| `MICROSOFT_2016_10K` | Document: Microsoft, annual report (Form 10-K), fiscal year 2016. |
| `MICROSOFT_2023_10K` | Document: Microsoft, annual report (Form 10-K), fiscal year 2023. |
| `NETFLIX_2015_10K` | Document: Netflix, annual report (Form 10-K), fiscal year 2015. |
| `NETFLIX_2017_10K` | Document: Netflix, annual report (Form 10-K), fiscal year 2017. |
| `NIKE_2018_10K` | Document: Nike, annual report (Form 10-K), fiscal year 2018. |
| `NIKE_2019_10K` | Document: Nike, annual report (Form 10-K), fiscal year 2019. |
| `NIKE_2021_10K` | Document: Nike, annual report (Form 10-K), fiscal year 2021. |
| `NIKE_2023_10K` | Document: Nike, annual report (Form 10-K), fiscal year 2023. |
| `PAYPAL_2022_10K` | Document: PayPal, annual report (Form 10-K), fiscal year 2022. |
| `PEPSICO_2021_10K` | Document: PepsiCo, annual report (Form 10-K), fiscal year 2021. |
| `PEPSICO_2022_10K` | Document: PepsiCo, annual report (Form 10-K), fiscal year 2022. |
| `PEPSICO_2023Q1_EARNINGS` | Document: PepsiCo, earnings release, fiscal year 2023, quarter 1. |
| `PEPSICO_2023_8K_dated-2023-05-05` | Document: PepsiCo, current report (Form 8-K), dated 2023-05-05. |
| `PEPSICO_2023_8K_dated-2023-05-30` | Document: PepsiCo, current report (Form 8-K), dated 2023-05-30. |
| `PFIZER_2021_10K` | Document: Pfizer, annual report (Form 10-K), fiscal year 2021. |
| `Pfizer_2023Q2_10Q` | Document: Pfizer, quarterly report (Form 10-Q), fiscal year 2023, quarter 2. |
| `ULTABEAUTY_2023Q4_EARNINGS` | Document: Ulta Beauty, earnings release, fiscal year 2023, quarter 4. |
| `ULTABEAUTY_2023_10K` | Document: Ulta Beauty, annual report (Form 10-K), fiscal year 2023. |
| `VERIZON_2021_10K` | Document: Verizon, annual report (Form 10-K), fiscal year 2021. |
| `VERIZON_2022_10K` | Document: Verizon, annual report (Form 10-K), fiscal year 2022. |
| `WALMART_2018_10K` | Document: Walmart, annual report (Form 10-K), fiscal year 2018. |
| `WALMART_2019_10K` | Document: Walmart, annual report (Form 10-K), fiscal year 2019. |
| `WALMART_2020_10K` | Document: Walmart, annual report (Form 10-K), fiscal year 2020. |
| `fed-mpr-2026-07` | Document: Federal Reserve Board, Monetary Policy Report, July 2026. |
| `lost-in-the-middle` | Document: Lost in the Middle, Transactions of the Association for Computational Linguistics, 2024. |
| `nist-ai-rmf-1-0` | Document: NIST, Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1. |

#### The row

- **Stored name:** `text-embedding-3-small+meta-v1`. Vectors are made by the same model as the
  baseline (`text-embedding-3-small`, no `dimensions` setting), so the label is the only change.
- **Same chunks.** The chunks already stored for the small model are copied as new rows under the
  new name, with the same document, chunk number, text, token count, pages and section. Only the
  vector differs. Rows are only added: none is updated or deleted, and the small model's rows must
  be identical before and after (compared by a hash of each row). Scope: the two evaluation
  workspaces, 14,269 chunks (113 golden and 14,156 FinanceBench).
- **Questions.** The 197 question vectors are the baseline's stored small-model vectors, so the
  two arms differ in the chunk vectors only, and no question is embedded again.
- **Search and scoring.** Vector search only, exact cosine distance, top 5, filtered by workspace
  and by embedding model, ties by chunk id, scored on retrieval only against the vector-only
  retrieval baseline, with the arms paired by question id.
- **Checks, as in row 7.** Every vector has exactly 1,536 finite numbers and a length within 0.01
  of 1; the tokens billed are within 1% of the tokens of the exact texts that were embedded
  (label included, counted with the same tokenizer); every chunk has its new row; every vector is
  in the embedding cache; the model name the API reports is recorded.
- **Cost, from the labels above.** A label with its blank line is 15 to 27 tokens (19.5 on average
  over the chunks), so the labels add 278,074 tokens to the 11,383,525 tokens of the chunks:
  11,661,599 tokens at $0.02 per million, which is $0.2332 (the chunks without labels cost
  $0.2277, so the labels add $0.0056). The chunk counts of the two `BLOCK` documents in this
  estimate (220 and 307) come from cutting their PDFs again; the dry run prints the counts
  stored in the database. The worst case, every chunk carrying the longest label (27
  tokens), is 11,768,788 tokens, $0.2354. The golden pilot is 113 chunks, 91,512 tokens, $0.0018.
  Questions: nothing is sent, $0.
- **Caps.** Pilot $0.01. The whole chunk step, pilot included, $0.26. Each request's vectors are
  saved to the embedding cache and stored before the next request, so a stop loses nothing and a
  rerun sends only what is missing.
- **Stops.** A free dry run first (it sends nothing, prints the counts, the cost against each cap
  and the label of every document); then the golden pilot on its own; then the rest of the chunks;
  then the free scoring and the keep rule.
- **The keep rule, unchanged.** recall@5 rises by at least 0.030 over the 189 answerable
  questions against the vector-only retrieval baseline; the paired bootstrap (10,000 resamples,
  seed 20261201) gives a 95% interval entirely above 0; and golden recall@5 falls by at most one
  question (0.026). The reranker condition does not apply. A rise of 0.030 over 189 questions is a
  gain of about 5.7 in the sum of the questions' recall, about six questions found in full.
- **If it is kept.** A paid run (answers and judge) from an empty answer cache for the new setup,
  capped at $1.50. If "correct" or faithfulness falls by more than 0.05 against row 1, the run
  stops for a decision. A dropped change keeps its retrieval-only row.

#### What a result will and will not show

- **The labels are easy here.** They copy the company, the kind of filing and the period from the
  file names of the FinanceBench set, which are tidy, and the questions themselves name the
  company and the year. Files that a user uploads may be called anything ("report_final_v2.pdf"),
  and for them the same information would have to come from the text of the document. A gain in
  this row would show what a label can add when the names are clean. It would not show that the
  same gain holds for uploaded files, and a result of no gain would be informative too.
- **The name and the filing can disagree.** The year in a name is the fiscal year, which can differ
  from the dates a filing prints. The two `BLOCK` documents were filed when the company was called
  Square, so their display name is written by hand as "Block (formerly Square)": the one label that
  holds more than the file name says. Every other label follows the name.
- **The same label sits on every chunk of a document.** That can pull the chunks of the right
  filing together without choosing the right page among them.
- **One wording only.** Only the label wording `meta-v1` is tested. The golden set has 39 answerable
  questions, so one question moves its recall by 0.026.

### Result of row 8: a fixed label on each chunk, dropped

Run once, on 2026-12-01 (the score file's UTC stamp is 2026-12-02T02:38), on commit `7ac4e84`
with a clean working tree, with the settings fixed above and none changed. The baseline is the
vector-only retrieval baseline above (`20261201T194232Z_golden+financebench_naive-retrieval-only.json`).
The score file is
`eval/results/20261202T023812Z_golden+financebench_naive-text-embedding-3-small-meta-v1-retrieval-only.json`
(local, git-ignored). All 197 question vectors were the baseline's stored small-model vectors, so
the scoring sent nothing to OpenAI and cost $0.

How the vectors were made, and what was checked:

| Step | What | Tokens billed | Cost |
| --- | --- | --- | --- |
| Pilot | 113 golden chunks, on their own | 91,501 | $0.001830 |
| Chunks | 14,156 FinanceBench chunks, 689 seconds | 11,569,749 | $0.231395 |
| Questions | no question step | 0 | $0 |

The cost in all was $0.233225, under the $0.26 cap. Each step billed exactly the tokens of the
exact texts that were embedded (label included). The API reported the model name
`text-embedding-3-small`. All 14,269 chunk vectors have 1,536 finite numbers, with lengths between
0.9994 and 1.0006. Every labelled row is identical to its small-model twin in text, pages, section
and token count (checked across all 84 FinanceBench filings and the 3 golden documents), and no
stored text starts with the label. Every vector is in the embedding cache, and no cache entry is a
chunk without its label. The small model's rows were identical before and after every step,
compared by a hash of each row.

recall@5 and MRR, the baseline to the labelled chunks:

| | recall@5 | MRR |
| --- | --- | --- |
| All 197 (189 answerable) | 0.503 to **0.511** | 0.332 to **0.357** |
| golden (39 answerable) | 1.000 to 0.949 | 0.753 to 0.738 |
| financebench (150) | 0.373 to 0.397 | 0.222 to 0.258 |
| multi_section (38) | 0.237 to 0.250 | 0.198 to 0.224 |

The other question types did not move in recall@5 (single_fact 0.508 to 0.515, table_lookup 1.000,
definition 1.000). Question by question, recall@5 was higher with the label on 16 questions (all
FinanceBench), lower on 15 (2 golden and 13 FinanceBench) and the same on 158. The two golden
questions that were lost are `paper-13` (`lost-in-the-middle`) and `nist-10` (`nist-ai-rmf-1-0`),
both from 1.00 to 0.00.

**The keep rule applied, as written above** (paired bootstrap over the 189 answerable questions,
10,000 resamples, seed 20261201; the reranker condition does not apply):

| Condition | Result | |
| --- | --- | --- |
| recall@5 rises by at least 0.030 | +0.0079 (0.5026 to 0.5106) | fails |
| the 95% interval of the gain lies entirely above 0 | -0.045 to +0.064, which includes 0 | fails |
| golden recall@5 falls by at most one question | it fell by two (`paper-13` and `nist-10`) | fails |

**Verdict: dropped. The plain small model stays.** All three conditions fail. No answer or judge
run was made, because the rule stops a change at the retrieval step.

**Where the label helped: the filing, not the page.** Of the 150 FinanceBench questions, the right
filing was among the top 5 chunks for 138, against 132 for the baseline (12 questions gained it,
6 lost it). A right page was among the top 5 for 63, against 61 (15 gained, 13 lost). So the label
did what it was meant to do, which is to find the right filing, but that was not the main problem:
for 71 of the 132 questions where the baseline had the right filing, no right page was in the top
5, and the label barely changed that. What remains is choosing the page inside a filing.

**Speed and cost, not part of the rule.** A search took 0.090 s per question on average against
0.143 s for the baseline. The labels add about 19.5 tokens to each chunk, which raised the chunk
cost of the FinanceBench chunks from $0.2259 (11,294,185 tokens) to $0.2314. No question is embedded again.

**What stays in the database.** The labelled vectors are kept in the evaluation database but are
not used: 14,269 chunk rows beside the small model's and the large model's, and 14,269 entries in
the embedding cache. Every search filters by embedding model, so none of them can be found by a
search with the small model, and the checks that count stored chunks count each model's rows
separately.

**What this result does and does not show.** It covers one label wording (`meta-v1`) built from
clean file names. The FinanceBench names are tidy and the questions themselves name the company and
the year, so this is the easy case: files that a user uploads may be called anything, and for them
the same information would have to come from the text of the document. The result says nothing
about labels built that way. The golden set has 39 answerable questions, so one question moves its
recall by 0.026, and the two lost questions come from two different documents.

### Row 9: contextual enrichment, part two: model-written notes (not run)

Never built: this is the idea only. A short note per chunk, written from the neighbouring pages (not
the whole document), with its own fixed settings and cost cap before any run.
