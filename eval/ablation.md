# Ablation table

One row per change. Every row uses the same 197 questions and the same judge, so the only
thing that differs between rows is the change named in the first column. The exceptions say so:
rows 2, 3 and 4 were tested on a smaller set and then dropped (see [Rows 2 and 3](notes/baseline-and-parsing.md#rows-2-and-3-the-parser-and-structure-aware-chunks-15-documents)
and [Row 4](notes/baseline-and-parsing.md#row-4-parentchild-chunks-pilot-design-and-decision-rule-fixed-before-the-pilot)), and row 5 was scored on retrieval only, with no answer model and no judge, on all 197
questions (see [Result of row 5](notes/retrieval.md#result-of-row-5-hybrid-search-dropped)). Row 6 was dropped on speed and memory from a timing run on 10
questions, and its recall was not measured (see [Result of row 6](notes/retrieval.md#result-of-row-6-reranker-dropped-on-speed-and-memory)). Row 7 was scored on
retrieval only, on all 197 questions, and dropped (see [Result of row 7](notes/retrieval.md#result-of-row-7-embedding-model-dropped)). Row 8 was scored the
same way and dropped (see [Result of row 8](notes/retrieval.md#result-of-row-8-a-fixed-label-on-each-chunk-dropped)). Row 10 is judged with the revised judge
(`v2`/`f2`), so its Correct and Faithfulness compare with row 1 judged again, not with the row 1
line (see [Result of row 10](notes/answers.md#result-of-row-10-answers-with-citations-kept)).

## Summary

| Row | Change | recall@5 | MRR | Correct | Faithfulness | Abstains on unanswerable | Wrongly abstains | Latency / question | Cost / question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Naive baseline | Fixed chunks, vector search, one LLM call | 0.503 | 0.331 | 0.487 | 0.647 | 1.000 (8 of 8) | 0.370 | 1.41 s | $0.0043 |
| 2. Parser change | Docling instead of pypdf, same fixed chunks. **No gain, dropped**: tested on 15 documents and 81 questions, not the 197 (see [Rows 2 and 3](notes/baseline-and-parsing.md#rows-2-and-3-the-parser-and-structure-aware-chunks-15-documents)) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 3. Structure-aware chunks | Chunks split on headings, tables kept whole, on Docling's text. **Worse, dropped**: tested on 15 documents and 81 questions, not the 197 (see [Rows 2 and 3](notes/baseline-and-parsing.md#rows-2-and-3-the-parser-and-structure-aware-chunks-15-documents)) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 4. Parent/child chunks | Search small pieces of each page, read the whole page. **No gain, dropped**: pilot on 15 documents and 81 questions, not the 197 (design, rule and result in [Row 4](notes/baseline-and-parsing.md#row-4-parentchild-chunks-pilot-design-and-decision-rule-fixed-before-the-pilot)) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 5. Hybrid search | Vector list plus keyword list, merged by reciprocal rank fusion. **Worse, dropped**: scored on retrieval only (no answer model, no judge) on all 197 questions, so the answer columns are n/a; compared with the vector-only retrieval baseline, which has recall@5 0.503 and MRR 0.332 (rule and result in [Result of row 5](notes/retrieval.md#result-of-row-5-hybrid-search-dropped)) | 0.365 | 0.274 | n/a | n/a | n/a | n/a | 6.19 s (median search only; baseline 0.16 s) | $0 |
| 6. Reranker | BGE base cross-encoder reorders the top 30 vector candidates, top 5 kept. **Dropped on speed and memory**, from a timing run on 10 questions: median added latency 33.7 s against the 1.0 s limit, peak memory 2,355 MB against the 2,000 MB limit. **Recall and MRR were not measured** (see [Result of row 6](notes/retrieval.md#result-of-row-6-reranker-dropped-on-speed-and-memory)) | not measured | not measured | n/a | n/a | n/a | n/a | +33.7 s (median, reranking step only) | $0 |
| 7. Embedding model | `text-embedding-3-large` shortened to 1536 numbers instead of `text-embedding-3-small`, same chunks. **Dropped**: scored on retrieval only (no answer model, no judge) on all 197 questions; recall@5 rose by 0.019 (95% interval -0.040 to +0.077) and two golden questions were lost, so all three conditions of the keep rule fail (rule and result in [Result of row 7](notes/retrieval.md#result-of-row-7-embedding-model-dropped)) | 0.521 | 0.369 | n/a | n/a | n/a | n/a | 0.084 s (mean search only; baseline 0.143 s) | $0.0000043 to embed a question; $1.48 once for the chunks |
| 8. Fixed label on each chunk | A line built from the document's name (company, kind of filing, period) is put in front of each chunk before it is embedded; same model, same stored text. **Dropped**: scored on retrieval only (no answer model, no judge) on all 197 questions; recall@5 rose by 0.008 (95% interval -0.045 to +0.064) and two golden questions were lost, so all three conditions of the keep rule fail (rule and result in [Result of row 8](notes/retrieval.md#result-of-row-8-a-fixed-label-on-each-chunk-dropped)) | 0.511 | 0.357 | n/a | n/a | n/a | n/a | 0.090 s (mean search only; baseline 0.143 s) | $0 to embed a question; $0.23 once for the chunks |
| 10. Answers with citations | The model answers in JSON and cites, for each claim, the number of the passage that supports it (prompt `v2`); the code records the chunk. **Kept**, on a thin margin: CS 79 of 189 against a line of 78 (see [Result of row 10](notes/answers.md#result-of-row-10-answers-with-citations-kept)). Judged with the revised judge (`v2`/`f2`): on that judge row 1 scores Correct 0.513 and Faithfulness 0.739 | 0.503 | 0.332 | 0.481 | 0.769 | 1.000 (8 of 8) | 0.381 | 2.79 s | $0.0046 |
| 11. Verifier | Each answer's claims are checked against the passages they cite: first with no model (the cited passage was shown, and the claim's numbers appear in it), then by a separate checking model. **Ended without a result, nothing kept**: the checks with no model flagged 9 of row 10's 79 correct-and-supported answers against a stop line of 3, and the checking model agreed with the hand labels on 11 of 50 against a pass mark of 40. Cost $0.0117 (see [Row 11: free stage and calibration results](notes/answers.md#row-11-free-stage-and-calibration-results)) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 12, part one. Router | A rule-based router sorts each question as simple or complex from its wording alone. **Free checks only, no answers, nothing kept**: 90 complex and 107 simple; plain vector search over the 189 answerable questions gives recall@5 0.503, recall@10 0.627 and recall@15 0.664. Cost $0 (rules in [Row 12: settings fixed before any call, part one](notes/answers.md#row-12-settings-fixed-before-any-call-part-one)) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 12 control. Ten passages | Row 10's pipeline, but the answer model is given the top 10 passages from vector search instead of 5. **Kept**: all seven lines of its keep rule hold against row 10; CS 97 of 189 against a line of 85, and "correct" 109 of 189 against row 10's 91 (see [Row 12 control: result](notes/answers.md#row-12-control-result)). Support was judged on the 10 passages shown. Cost of the row $1.8411. The recall column gives recall@10 | 0.627 | n/a | 0.577 | 0.844 | 1.000 (8 of 8) | 0.286 | 2.10 s | $0.0087 |

How to read the columns:

- **recall@5** is, for each answerable question, the share of its expected pages found in the
  top 5 chunks from the right document, averaged over the questions. A question with two
  expected pages and one found scores 0.5. The "at least one right page" counts in the notes on
  row 1 are a looser measure, so they do not equal recall@5 times the number of questions.
- **Correct** is the share of all 189 answerable questions the judge accepted. A wrong answer
  and an "I don't know" both count as not correct. Among the 119 answers the judge actually saw,
  77.3% were accepted.
- **Faithfulness** is the share of those 119 answers whose every claim is supported by the
  passages the model was shown. "I don't know" answers are not checked.
- **Wrongly abstains** is the share of answerable questions answered "I don't know".
- **Cost / question** is the answer model plus the question embedding. It does not include the
  judge (see [Cost](notes/baseline-and-parsing.md#cost)).

## Where the notes are

This file is the summary. The rules, settings, results and decisions behind each row are in five
files, split by subject. Each says which rules were committed before the run they judge, and which
changed afterwards.

| Notes | What they hold | Start with |
| --- | --- | --- |
| [Baseline and parsing](notes/baseline-and-parsing.md) | Rows 1 to 4: the naive baseline, the three PDF parsers, structure-aware and parent/child chunks, and what reading the PDFs loses | [Row 1](notes/baseline-and-parsing.md#row-1-naive-baseline), [Rows 2 and 3](notes/baseline-and-parsing.md#rows-2-and-3-the-parser-and-structure-aware-chunks-15-documents), [Row 4](notes/baseline-and-parsing.md#row-4-parentchild-chunks-pilot-design-and-decision-rule-fixed-before-the-pilot), [Lost characters](notes/baseline-and-parsing.md#lost-characters-and-pages-without-text-87-evaluation-documents) |
| [Retrieval](notes/retrieval.md) | Rows 5 to 9: the keep rule, hybrid search, the reranker, the larger embedding model and the label on each chunk | [The keep rule](notes/retrieval.md#the-keep-rule), [Row 5](notes/retrieval.md#result-of-row-5-hybrid-search-dropped), [Row 6](notes/retrieval.md#result-of-row-6-reranker-dropped-on-speed-and-memory), [Row 7](notes/retrieval.md#result-of-row-7-embedding-model-dropped), [Row 8](notes/retrieval.md#result-of-row-8-a-fixed-label-on-each-chunk-dropped), [Row 9](notes/retrieval.md#row-9-contextual-enrichment-part-two-model-written-notes-not-run) |
| [Answers](notes/answers.md) | Rows 10 to 12: the judge and its failed calibration, answers with citations, the verifier, the router and the ten passages that were kept | [The judge](notes/answers.md#result-of-the-judge-calibration-fails-both-pass-marks), [Row 10](notes/answers.md#result-of-row-10-answers-with-citations-kept), [Row 11](notes/answers.md#row-11-free-stage-and-calibration-results), [Row 12 control](notes/answers.md#row-12-control-result) |
| [Security](notes/security.md) | Rows 13 to 15: hidden text, wrapping, output cleaning, the red-team set and row-level security | [The red-team set](notes/security.md#the-red-team-set), [Row 13](notes/security.md#arm-b-on-the-red-team-set-result-row-13), [Row 14](notes/security.md#row-14-decision-after-arms-c-and-d-not-kept), [Row 15](notes/security.md#row-15-line-2-on-the-row-12-controls-answers-result), [Row-level security per workspace](notes/security.md#row-level-security-per-workspace) |
| [The web app](notes/web-app.md) | Decisions, limits, results and the faults found by eye. No row: no measured part changed | [Decisions](notes/web-app.md#decisions), [The end-to-end run](notes/web-app.md#the-end-to-end-run-and-the-isolation-check-result-paid-0032931), [The web app as it stands](notes/web-app.md#the-web-app-as-it-stands) |

The commit ids in these notes are the ones in this repository. Score files saved before 2026-12-25
record older ids for the same commits: [commit-map.txt](commit-map.txt) lists both.
