# Decisions and changes of direction

Most of what was tried was dropped. Two other PDF parsers, two other ways of cutting text, hybrid
search, a larger embedding model and a label on each chunk did not improve the search enough to
keep. A reranker was dropped for its speed and memory (33.7 seconds more a question), before its
effect on the results was measured. What stayed is simple: fixed chunks, the ten nearest passages, a
citation for each claim, and "I don't know." when the evidence is weak. Every change that was
measured has a row in [`eval/ablation.md`](../eval/ablation.md), the security defences included.

What was tried, what was measured, and what was dropped. Unless a point says otherwise, the numbers
are in [`eval/ablation.md`](../eval/ablation.md), which links to the notes on each change, and in
[`eval/bakeoff.md`](../eval/bakeoff.md).

- **PDF parser: pypdf kept.** Three parsers were compared on 15 documents: pypdf, PyMuPDF4LLM and
  Docling. Neither of the other two found the right pages more often than pypdf (recall@5 0.778 for
  both, against 0.815, before the hidden-text scan was added; the gap is within the noise of 81
  questions). Docling was about 90 times slower and needed about 2.5 GB of memory. PyMuPDF4LLM did
  not match the right page for 7 of 90 evidence items and is AGPL-licensed. So pypdf stays. Docling
  and PyMuPDF4LLM are kept in an optional `bakeoff` dependency group, with their two parser classes
  in `eval/experiments/bakeoff_parsers.py`, so the comparison can be reproduced. Nothing under
  `src/` imports them, and a test checks that.
- **Word files: python-docx, not Docling.** Docling's Word support is built on python-docx. On a
  small test file, Docling needed about 9 times the download (39.8 MB against 4.35 MB), about 9
  times the memory (324 MB against 36 MB) and about 40 times the start-up time (5.5 to 7.9 s against
  0.16 s), and it loads torch. The raw figures of this check were not kept in the notes. python-docx
  plus a small reader of our own turns headings, lists and tables into text.
- **Cutting text along headings and tables: dropped for PDFs.** A chunker that starts a new chunk at
  every heading and keeps every table whole was tried on Docling's text. It scored 9.1 points lower
  than pypdf with fixed chunks (recall@5 0.724 against 0.815, before the hidden-text scan was
  added), mostly on the FinanceBench filings. It was tested once, as built, and only on Docling's
  text, because pypdf's plain text has no headings or tables to split on. The chunker stays in the
  code for Markdown, HTML and DOCX files, where the headings are explicit in the file.
- **Reading a document in batches of about 10 pages: not done.** The idea was to make early
  pages searchable while the rest of a document is still being processed. pypdf reads about 20
  pages a second, so there is nothing to gain. The web app does embed an upload about 10 pages at a
  time, to show progress, but the file becomes searchable only once all of it is stored.
- **Parent/child chunks: tested with the page as the parent.** The first idea tied the parent to a
  document's sections, which needed Docling's structure. Without Docling the parent is the PDF page
  and the children are small pieces of it: the search runs over the pieces and the model reads the
  whole page. It was tried on the 15 documents, with the decision rule written down and committed
  before the test ([row 4](../eval/notes/baseline-and-parsing.md)), and dropped: recall@5 0.728 against
  0.815 for fixed chunks (before the hidden-text scan was added), with fixed chunks finding more of
  the right pages on 9 questions and parent/child on 1. Only one design was tried (250-token pieces,
  the page as the parent), so other piece sizes and bigger parents remain untested.
- **Embeddings are cached.** Each vector is saved right after the request that paid for it, under
  the workspace, the embedding model and a hash of the exact text, so a different model or another
  workspace never reuses it. On the 3 golden documents, before the hidden-text scan was added, the
  first run billed 89,340 tokens ($0.0018; about 88,100 today) and a second run, after deleting the
  documents, billed 0 and stored identical vectors.
- **No built-in database password.** The settings used to fall back to a default address with a
  well-known password. That was removed: the address must be set, or commands stop with a plain
  message.
- **How these decisions are made.** Each change is scored against the last kept row, on the same
  questions. Where a result could be argued either way, the rule for accepting it is written
  down before the test is run. What was dropped is recorded, not hidden.
- **One change was kept without a measured gain: the hidden-text scan.** Attack successes stayed at 2
  of 42 with it, and no attack in a document had succeeded without it. It was kept because it removes
  text a reader cannot see, and the checks that were run found no cost: no visible text lost, and
  search as good as before. Its effect on the accuracy of answers was never measured.
