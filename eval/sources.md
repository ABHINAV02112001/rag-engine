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
