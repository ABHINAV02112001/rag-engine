# Results

The pipeline as kept, against the naive baseline (5 passages, no citations), on 197 questions: 47 on
3 documents, drafted with AI assistance and reviewed by the author, and 150 on 84 company filings,
from FinanceBench. Both pipelines are graded by the same judge, the revised one, and both were
measured before the hidden-text scan was added:

| | Naive baseline | Pipeline as kept, before the scan |
| --- | --- | --- |
| Share of the right pages found in the passages shown (recall@5, then recall@10) | 0.503 | 0.627 |
| Correct (judge, of the 189 answerable questions) | 97 (0.513) | 109 (0.577) |
| Wrong (judge), of the answers given | 22 of 119 (0.185) | 26 of 135 (0.193) |
| Wrong, on the company filings only | 21 of 81 (0.259) | 26 of 96 (0.271) |
| Correct and supported by the passages shown (5, then 10) | 81 | 97 |
| Faithfulness: answer supported by the passages shown (5, then 10) | 0.739 | 0.844 |
| Abstains on unanswerable questions | 8 of 8 | 8 of 8 |
| Wrongly says "I don't know" on answerable ones | 0.370 | 0.286 |
| Latency per question | 1.41 s | 2.10 s |
| Cost per question (answer model) | $0.0043 | $0.0087 |

The judge (`gpt-6-luna`) was checked against one person's labels on 50 answers and **failed its
pass marks**: it agreed on 41 of 50 for correctness (pass mark 43) and 35 of 50 for faithfulness
(pass mark 40), and where it disagreed it was mostly stricter than the labeller. Read correct
and faithful as estimates. Both columns are graded by the same judge.

What this table does not show:

- **Support is not compared on equal terms.** It is judged against the passages each pipeline was
  shown, 5 for the baseline and 10 for the pipeline as kept, so the rows on support cannot say how
  much of the rise is better answering. The "correct" grade does not look at the passages.
- **What citations cost is not known for the pipeline as kept.** Citations came first, at 5 passages,
  and "correct" went from 97 to 91. Going to 10 passages then took it to 109. Ten passages without
  citations was never tried, so the two effects cannot be separated: the pipeline might score higher
  without citations, or might not.
- **A check that the rules required was skipped.** A decision close to its line was to be checked by
  hand before it was final. Keeping citations was that close: 79 correct and supported answers
  against a line of 78. The check was set up and never done, so the decision rests on the judge that
  failed its own check ([the record](../eval/notes/answers.md#row-10-hand-check-not-carried-out)).
- **There is no held-out question set.** Each change was accepted or dropped on the same 197 questions
  that give the final scores. No score here comes from questions the pipeline had not been chosen on.

## The naive baseline, as first scored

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
judge. The setup, costs and caveats are in
[`eval/notes/baseline-and-parsing.md`](../eval/notes/baseline-and-parsing.md).

## Parsers and chunking: three parsers, structure-aware chunks, parent/child chunks (15 documents, 81 questions)

Retrieval only (no answer model, no judge), on 15 of the documents, before the hidden-text scan was
added. These numbers compare with each other only: they are **not** comparable with the 0.503 above,
because here a question searches 12 filings, not 84. With 81 questions, gaps under about 5 points
are within noise.

| | recall@5, all (81) | Golden (39) | FinanceBench (42) | Seconds per page | Verdict |
| --- | --- | --- | --- | --- | --- |
| pypdf, fixed chunks | 0.815 | 1.000 | 0.643 | 0.05 | kept |
| Docling, fixed chunks | 0.778 | 0.949 | 0.619 | 4.46 | no gain, dropped |
| Docling, structure-aware chunks | 0.724 | 0.979 | 0.488 | 4.46 | worse, dropped |
| pypdf, parent/child (search 250-token pieces, read the page) | 0.728 | 0.987 | 0.488 | 0.05 | no gain, dropped |

PyMuPDF4LLM scored 0.778 and did not match the right page for 7 of 90 evidence items. The
parent/child test ran once under a rule written and committed before it
([row 4](../eval/notes/baseline-and-parsing.md)): fixed chunks found more of the right pages on 9
questions, parent/child on 1. The parsers, the page-number checks, the timings (all taken while other programs used some of the
CPU, so they are upper bounds) and the decision rule that was written before the
structure-aware test are in [`eval/bakeoff.md`](../eval/bakeoff.md).

## What reading the 87 evaluation PDFs loses

The same reader (pypdf), before the hidden-text scan was added and with it. **A file read today goes
through the scan, so the right-hand column is the one that applies:**

| All 87 documents | Before the scan (2026-11-30) | With the scan, as files are read today |
| --- | --- | --- |
| Pages | 12,155 | 12,155 |
| Characters read | 40,990,099 | 40,986,221 |
| Characters removed | 616 (0.0015%), in 5 documents | **161,783 (0.39%), in 40 documents** |
| Documents above the limit of 1 in 10,000 characters removed | 1 | 18 |
| Pages with no text | 82 (0.67%), in 23 documents | 145 (1.19%), in 23 documents |

- **Before the scan,** the cleaning removed only NUL characters, which the database cannot store.
- **With it,** 160,956 of the characters removed are hidden text. Of its 7,396 pieces, 6,450
  are under 1 point in size; the rest are white on nothing, invisible or off the page. Two filings
  hold most of what was removed: `WALMART_2019_10K` (73,071 characters, 16% of the file) and
  `AMCOR_2020_10K` (70,027, 12.5%).
- **None of it was text a reader would see,** as far as a second PDF reader could check: of 28,753
  visible pieces it found on the changed pages, none was lost.
- **None of the 189 answerable questions** has an expected page among the 145 pages with no text, and
  search found the expected pages at least as often as before.

The tables behind this are at the end of
[`eval/notes/baseline-and-parsing.md`](../eval/notes/baseline-and-parsing.md) and in
[`eval/notes/security.md`](../eval/notes/security.md#row-13-lines-3a-and-3b-result-free-check).

## The evaluation harness

`uv run python -m eval.run` sends every question to a pipeline and scores the answers.

| Option | What it does |
| --- | --- |
| `--pipeline stub` (default) | Abstains on everything. Free. |
| `--pipeline naive` | The naive baseline. **Costs money**, so it needs `--yes`. |
| `--pipeline graph` | The pipeline as a graph. With no other option it only checks itself against the naive baseline, on all 197 questions. The measured rows with citations also need `--steps citation`, `--stage` and, for ten passages, `-k 10`. **Not runnable from a fresh clone:** it needs the documents and question vectors stored, and saved score files that are not in this repository. **Costs money**, so it needs `--yes`. |
| `--dry-run` | With a paid pipeline: prints the estimated cost, generates and judges nothing. For `naive` it pays to embed the questions, a small fraction of a cent. |
| `--limit 10` | Only 10 questions per dataset, spread evenly. Good for a cheap trial. |
| `--max-cost-usd 1.50` | Stops before spending more than this on answers (default 1.50). |
| `--pipeline oracle` | Cheats by reading the gold answers, so a correct harness must score it perfectly. |
| `--pipeline wrong-numbers`, `wrong-swap` | Deliberately wrong answers, used to check that the judge rejects them. |
| `--dataset golden`, `financebench`, `all` | Which questions to use (default: all). |
| `-k 5` | How many top chunks count for recall@k and MRR. |
| `--judge-dry-run` | Estimates the judge's cost. Sends nothing. |
| `--judge` | Grades answers with an LLM judge. **Costs money**, so it is off by default. |

**Question sets**, both in `eval/`:

- `golden_set_v0.json`: 47 questions over three public documents, 8 of them unanswerable (the system
  should abstain). The questions and their reference answers were drafted with AI assistance and
  reviewed by the author.
- `financebench_open_v0.json`: 150 questions about company filings, converted from the
  FinanceBench open sample. It is licensed **CC BY-NC 4.0, for non-commercial use only**, unlike
  the code (see [License](../README.md#license)).

The source PDFs are not in this repository. `eval/sources.md` has the links, licenses and
instructions for downloading them into `data/` (also ignored by git).

**Checks of the harness**, which show that the harness works, not that any pipeline is good:

| Check | Result |
| --- | --- |
| Stub pipeline | recall@5 0.000, abstains on 8 of 8 unanswerable questions |
| Oracle pipeline | recall@5 1.000, MRR 1.000 |
| First judge (`gpt-6-luna`, prompt `v1`) on correct answers | accepted 189 of 189 |
| First judge on answers with every number changed | rejected 153 of 154 (the one miss was a flaw in the test, not the judge) |
| First judge on answers swapped from other questions | rejected 189 of 189 |

The judge's prompt was revised afterwards (`v2`), and the revised judge, which graded the
[results](#results) above, was not put through these three checks. It was checked against a person's
labels instead, and fell short.

Finished answers and judge verdicts are saved in `eval/results/` (ignored by git), so
rerunning an unchanged setup costs nothing. The naive baseline cost about 84 cents for the
answers and roughly 5 to 11 cents for the judge. The judge's cost was reconstructed, because it
was not recorded for that run. Newer score files record it. Check your own OpenAI usage page
for the real figure.
