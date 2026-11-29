# Ablation table

One row per change. Every row uses the same 197 questions and the same judge, so the only
thing that differs between rows is the change named in the first column.

## Summary

| Row | Change | recall@5 | MRR | Correct | Faithfulness | Abstains on unanswerable | Wrongly abstains | Latency / question | Cost / question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Naive baseline | Fixed chunks, vector search, one LLM call | 0.503 | 0.331 | 0.487 | 0.647 | 1.000 (8 of 8) | 0.370 | 1.41 s | $0.0043 |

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
