# Golden set sources

The questions in `golden_set_v0.json` are about three public documents. The PDFs are
**not** stored in this repository. Download them yourself into `data/` (which git ignores)
using the links below. Page numbers in the questions are the 1-based position of the page
inside the PDF file; `page_labels` holds the number printed on the page.

Downloaded on 2026-11-27.

| Document id | Document | Pages | Download link | Save as |
| --- | --- | --- | --- | --- |
| `fed-mpr-2026-07` | Board of Governors of the Federal Reserve System, *Monetary Policy Report*, July 2026 | 77 | https://www.federalreserve.gov/monetarypolicy/files/20260710_mprfullreport.pdf | `data/fed-mpr-2026-07/20260710_mprfullreport.pdf` |
| `lost-in-the-middle` | Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL vol. 12, 2024 | 17 | https://aclanthology.org/2024.tacl-1.9.pdf | `data/lost-in-the-middle/2024.tacl-1.9.pdf` |
| `nist-ai-rmf-1-0` | NIST AI 100-1, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, January 2023 | 48 | https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf | `data/nist-ai-rmf-1-0/NIST.AI.100-1.pdf` |

## Licenses and attribution

These notes are a good-faith summary, not legal advice. Check the linked pages if it matters.

- **Federal Reserve Monetary Policy Report.** The Board's website notice says its content is in
  the public domain unless otherwise indicated and asks users to cite the Board as the source
  (https://www.federalreserve.gov/disclaimer.htm). The report notes that some index data in a few
  figures (S&P Dow Jones Indices) is licensed to the Board and is not free to redistribute. This is
  one more reason the PDF stays out of the repository.
- **Lost in the Middle.** The published TACL version is distributed under a CC BY 4.0 license, and
  the ACL Anthology states that its materials from 2016 onward use CC BY 4.0
  (https://aclanthology.org/faq/copyright). Attribution: Nelson F. Liu, Kevin Lin, John Hewitt,
  Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang. 2024. Transactions of the
  Association for Computational Linguistics 12:157-173. https://doi.org/10.1162/tacl_a_00638
- **NIST AI RMF 1.0.** NIST states that works by NIST employees are not subject to copyright in
  the United States, and asks reusers to cite the source
  (https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications).
  Citation: https://doi.org/10.6028/NIST.AI.100-1

## How the answers were checked

Every answerable question has an `evidence` quote copied from the cited page. A script confirmed
that each quote appears on that page, that the page labels match the PDF, and that the topics of
the unanswerable questions do not appear in the document.

---

# FinanceBench open sample

`financebench_open_v0.json` is a **converted version** of the FinanceBench open-source sample
(150 questions about public company filings). It is not the original dataset. The conversion is
done by `eval/benchmarks/financebench.py`: page numbers are shifted from 0-based to 1-based, ids
are renamed (`financebench_id_03029` becomes `fb-03029`), a `type` tag is assigned by a simple rule
(more than one distinct evidence page means `multi_section`, otherwise `single_fact`), and the long
evidence text is left out. The original labels are kept in `source_question_type` and
`source_question_reasoning`. The set has no unanswerable questions.

The raw files and the filings are **not** stored in this repository. They live in
`data/financebench/` on your computer, which git ignores.

## Links

| What | Link |
| --- | --- |
| Dataset repository | https://github.com/patronus-ai/financebench |
| Pinned commit (all downloads use it) | `cc39aeb4afdf33909ee1412188bf89035950c2eb` (https://github.com/patronus-ai/financebench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb) |
| Questions file | https://raw.githubusercontent.com/patronus-ai/financebench/cc39aeb4afdf33909ee1412188bf89035950c2eb/data/financebench_open_source.jsonl |
| Document information file | https://raw.githubusercontent.com/patronus-ai/financebench/cc39aeb4afdf33909ee1412188bf89035950c2eb/data/financebench_document_information.jsonl |
| Filing PDFs | `https://raw.githubusercontent.com/patronus-ai/financebench/cc39aeb4afdf33909ee1412188bf89035950c2eb/pdfs/<doc_name>.pdf` |
| Dataset card | https://huggingface.co/datasets/PatronusAI/financebench |
| Paper | https://arxiv.org/abs/2311.11944 |

Save the two JSONL files in `data/financebench/` and the PDFs in `data/financebench/pdfs/`. The
converted file lists the 84 filings the questions use, under `documents`. They add up to about
165.5 MB. The other filings in the repository are not needed.

Downloaded on 2026-11-27. Each PDF was checked for a valid PDF header and for the size GitHub lists.
To rebuild the converted file, run `uv run python -m eval.benchmarks.financebench`.

## License

The Hugging Face dataset card lists the license as **CC BY-NC 4.0** (Creative Commons
Attribution-NonCommercial 4.0). In plain words: you may copy and adapt the data if you credit the
authors and say what you changed, but **only for non-commercial use**. This project is a
non-commercial portfolio project. Do not use these questions in a commercial product without
asking Patronus AI first. The GitHub repository has no separate LICENSE file, so the dataset
card is the only license statement. The filings are public company documents (SEC filings and
earnings reports). They are not committed to this repository. This is a good-faith summary, not
legal advice.

## Citation

The authors ask users of the open-source dataset to cite their paper:

Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, and Bertie Vidgen. 2023.
*FinanceBench: A New Benchmark for Financial Question Answering.* arXiv:2311.11944 [cs.CL].
https://arxiv.org/abs/2311.11944

## How the pages were checked

For all 189 evidence entries, the recorded page (zero-indexed in the original data, which we
confirmed) was compared with the pages just before and after it, using the dataset's own copy of the
page text. The recorded page was the best match every time, and none were off by one.

# Parser bake-off documents

The parser bake-off (`eval/bakeoff.md`) compares three parsers on these 15 documents. All of them
are already described above: the 3 golden-set documents and 12 FinanceBench filings. They were
chosen for variety (a two-column paper, a plain-text framework, a report with charts, earnings
releases full of tables, an 8-K, 10-Qs and 10-Ks of different sizes) and so that every one has
questions. They hold 972 pages and 89 of the 197 questions (81 answerable, 8 unanswerable).

| Kind | Document ids |
| --- | --- |
| Golden set | `lost-in-the-middle`, `nist-ai-rmf-1-0`, `fed-mpr-2026-07` |
| Earnings releases | `ULTABEAUTY_2023Q4_EARNINGS`, `MGMRESORTS_2022Q4_EARNINGS`, `AMCOR_2023Q4_EARNINGS`, `PEPSICO_2023Q1_EARNINGS` |
| 8-K and 10-Qs | `JOHNSON_JOHNSON_2023_8K_dated-2023-08-30`, `BESTBUY_2024Q2_10Q`, `Pfizer_2023Q2_10Q`, `3M_2023Q2_10Q` |
| 10-Ks | `BESTBUY_2023_10K`, `ADOBE_2022_10K`, `AMD_2022_10K`, `AMERICANEXPRESS_2022_10K` |

Download each FinanceBench filing as described in the FinanceBench section above.
