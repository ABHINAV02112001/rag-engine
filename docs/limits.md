# Known limits

**When it gives an answer, about one in five is wrong:** 26 of 135 (19%). All 26 are on company
filings, where it is 26 of the 96 answers given (27%). That share did not improve on the baseline's.
The shipped pipeline is right more often because it answers more questions, not because its answers
are wrong less often.

**The two support figures are not like for like.** The baseline's answers were judged against the 5
passages it was shown, and the shipped pipeline's against 10. More passages give an answer more to be
supported by, so part of the rise may come from that alone.

**Nothing was tested on questions held back for the purpose.** Every choice, the ten passages
included, was made on the same 197 questions these scores come from, so they may flatter the result.

Correct, wrong and supported are graded by a model that fell short of its own accuracy check against
a person's labels, so read them as estimates.

The web app:

- **Answer quality on uploaded documents is not measured.** The scores in [results.md](results.md)
  come from fixed questions about 87 PDFs, 84 of them company filings. Your files and questions may
  do better or worse.
- **A new tab starts a new session.** The session's token lives in one browser tab: it survives a
  reload, but the app opened in another tab knows nothing of it, and closing the tab loses the way
  back to the files. They are still deleted after 24 hours.
- **An upload is lost if the server restarts while it is being processed.** Uploads run inside the
  server, with no queue that outlives it. The file is marked as failed with the reason, and has to
  be uploaded again. It still counts as one of the session's five, and after a crash its pages and
  tokens stay counted too. Files already stored are not affected.
- **It is built for one machine.** The limit on new sessions counts the address that connects.
  Behind a proxy that would be the proxy's own, so a request that carries a forwarded address
  (`X-Forwarded-For`) is refused a session unless the proxy has been named: set the environment
  variable `FORWARDED_ALLOW_IPS` to the proxy's address where the server is started (not in `.env`),
  and have the proxy add the visitor's address to that header. `*` is not accepted. A public server
  would also need its own limit on the size of a request.

The pipeline and its measurements:

- The pipeline is the simplest one the measurements kept: vector search for the top 10
  passages, an answer with citations (prompt v2), the output cleaning, and "I don't know" when
  the evidence is weak. Reranking, keyword (hybrid) search and parent/child chunks were measured
  and dropped; answer verification ended without a result and query rewriting is on hold (see
  `eval/ablation.md`). Plain `pypdf` text, so tables lose their layout.
- Sometimes a PDF letter pair such as "ti" is dropped from the extracted text (a known `pypdf`
  limit): the cleaning step counts it. Over the 87 evaluation PDFs that was 616 characters in 5
  documents, and 589 of them are in one 10-K (0.07%). Hidden text, which the scan removes on purpose,
  is far more: 160,956 characters
  ([both counts](results.md#what-reading-the-87-evaluation-pdfs-loses)). The other two parsers tried did not
  improve search enough to justify their cost
  (`eval/bakeoff.md`). What a second parser misses was measured on the 15 documents of the
  comparison only, not on all 87, on purpose: Docling would take about 15 hours for them.
- Scanned PDFs are rejected with a clear message: OCR is off. Single pages without text are not
  rejected and cannot be searched: 145 pages in the 87 evaluation PDFs with the scan on, 57 of them
  in one filing (`WALMART_2019_10K`, which has 155 pages) and 42 in another (`AMCOR_2020_10K`, 195).
  None of them holds an expected page of any answerable question, so the scores in
  [results.md](results.md) do not depend on them, but a question about such a page could not be
  answered.
- Retrieval quality for Markdown, HTML, Word, plain text and CSV files is **not measured**: every
  evaluation document is a PDF, so those readers are covered by tests only.
- Hidden text in HTML is only partly handled. Text hidden with `display:none`, the `hidden`
  attribute, `aria-hidden`, a simple `<style>` rule, a zero font size, zero opacity or an
  off-screen position is dropped, but white text on a white background looks like any other
  text and is **not detected**: it is read as ordinary text.
- Answers from the language model are not strictly repeatable. Saved answers make a rerun of
  the same setup reproduce the same numbers, on a machine that has the saved answers (they are
  git-ignored).
- The judge **failed its calibration against human labels**: on 50 answers labelled by one
  person it agreed on 41 for correctness and 35 for faithfulness, against pass marks of 43 and
  40. It is used anyway, the same for every row, so read correct and faithful as estimates. The one
  close decision that was to be checked by hand, keeping citations, was not checked.
- **There is no held-out question set.** The pipeline was chosen on the same 197 questions it is scored
  on, so its scores on new questions may be lower.
- **The golden results are weaker evidence than the FinanceBench results.** The golden questions and
  their reference answers were drafted with AI assistance and reviewed by the author, and the
  grading is done by the model judge above, whose calibration failed. So those scores lean on
  material a model produced and a model grades: the questions may suit what a model finds easy, and
  a mistake in a reference answer could go unnoticed. The FinanceBench questions and answers come
  from an outside source, though the same judge grades them. Read the two apart: "correct" went from
  37 to 39 of 39 on the golden set, and from 60 to 70 of 150 on FinanceBench. All 8 unanswerable
  questions are golden ones, so "8 of 8" has no outside support.
- **The judge is told that every reference answer was "written by a human expert".** That is not
  true of the golden set, so the judge may defer to those answers more than it should. How much this
  moves the scores was not measured. The wording was left unchanged deliberately: altering it would
  change the judge behind every published score.
- **The support score has no outside reference on either set.** Whether an answer is supported by
  its passages is one model's reading of another model's answer, and it is the weaker of the judge's
  two checks (35 of 50).
- The golden set is small (47 questions), so scores on it move in steps of about 2 points.
- The security limits, including the scan's unmeasured effect on answer accuracy and the
  superuser that bypasses row-level security, are listed under
  [Security limits](security.md#security-limits).
- Under row-level security, the hybrid keyword search cannot use its text index: the policy acts
  as a barrier and the text-match operator `@@` is not leakproof, so the workspace's rows are
  filtered one by one. The product does not use keyword search (it belongs to the dropped hybrid
  row), so nothing shipped is affected.
