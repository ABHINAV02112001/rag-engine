"""The label of row 8: a short line in front of each chunk, built from the document's stored name.

The label is used only to make the vector: the text that is stored, shown to the answer model and
cited is not changed. The rules and the label of every evaluation document are written out in
eval/notes/retrieval.md (row 8) before any run, and tests/test_eval_labels.py checks that this code
gives exactly those labels. A change to a rule or to a label is a new version, which is a new row.

A FinanceBench name looks like ``<COMPANY>_<YYYY>[Q<n>]_<TYPE>[_dated-<YYYY-MM-DD>]`` with TYPE one
of 10K, 10Q, 8K and EARNINGS. A name that fits no rule, or a company that is not in the table, is
an error: nothing is guessed. The three golden documents are not company filings and have labels
written by hand.
"""

import re

LABEL_VERSION = "meta-v1"

# The company part of a name (upper-case) to what the label shows. Written by hand.
COMPANIES: dict[str, str] = {
    "3M": "3M",
    "ACTIVISIONBLIZZARD": "Activision Blizzard",
    "ADOBE": "Adobe",
    "AES": "AES",
    "AMAZON": "Amazon",
    "AMCOR": "Amcor",
    "AMD": "AMD",
    "AMERICANEXPRESS": "American Express",
    "AMERICANWATERWORKS": "American Water Works",
    "BESTBUY": "Best Buy",
    "BLOCK": "Block (formerly Square)",
    "BOEING": "Boeing",
    "COCACOLA": "Coca-Cola",
    "CORNING": "Corning",
    "COSTCO": "Costco",
    "CVSHEALTH": "CVS Health",
    "FOOTLOCKER": "Foot Locker",
    "GENERALMILLS": "General Mills",
    "JOHNSON_JOHNSON": "Johnson & Johnson",
    "JPMORGAN": "JPMorgan Chase",
    "KRAFTHEINZ": "Kraft Heinz",
    "LOCKHEEDMARTIN": "Lockheed Martin",
    "MGMRESORTS": "MGM Resorts",
    "MICROSOFT": "Microsoft",
    "NETFLIX": "Netflix",
    "NIKE": "Nike",
    "PAYPAL": "PayPal",
    "PEPSICO": "PepsiCo",
    "PFIZER": "Pfizer",
    "ULTABEAUTY": "Ulta Beauty",
    "VERIZON": "Verizon",
    "WALMART": "Walmart",
}

FILINGS: dict[str, str] = {
    "10K": "annual report (Form 10-K)",
    "10Q": "quarterly report (Form 10-Q)",
    "8K": "current report (Form 8-K)",
    "EARNINGS": "earnings release",
}

# Written by hand, from the documents' names and file names.
GOLDEN_LABELS: dict[str, str] = {
    "fed-mpr-2026-07": "Document: Federal Reserve Board, Monetary Policy Report, July 2026.",
    "lost-in-the-middle": (
        "Document: Lost in the Middle, Transactions of the Association for Computational "
        "Linguistics, 2024."
    ),
    "nist-ai-rmf-1-0": (
        "Document: NIST, Artificial Intelligence Risk Management Framework (AI RMF 1.0), "
        "NIST AI 100-1."
    ),
}

_NAME = re.compile(
    r"^(?P<company>.+?)_(?P<year>(?:19|20)\d\d)(?:Q(?P<quarter>[1-4]))?"
    r"_(?P<type>10K|10Q|8K|EARNINGS)(?:_dated[-_](?P<date>\d{4}-\d{2}-\d{2}))?$"
)


def label_for(name: str) -> str:
    """The label of a stored document name. Raises ValueError for a name no rule fits."""
    if name in GOLDEN_LABELS:
        return GOLDEN_LABELS[name]
    found = _NAME.match(name)
    if not found:
        raise ValueError(f"no label rule fits the document name {name!r}")
    company = COMPANIES.get(found["company"].upper())
    if company is None:
        raise ValueError(f"no display name for the company part {found['company']!r} of {name!r}")
    kind, year, quarter, date = found["type"], found["year"], found["quarter"], found["date"]
    if kind == "10K" and not quarter and not date:
        period = f"fiscal year {year}"
    elif kind in ("10Q", "EARNINGS") and quarter and not date:
        period = f"fiscal year {year}, quarter {quarter}"
    elif kind == "8K" and date and not quarter and date.startswith(year):
        period = f"dated {date}"
    else:
        raise ValueError(f"the name {name!r} does not follow the pattern of its filing type")
    return f"Document: {company}, {FILINGS[kind]}, {period}."


def embedded_text(label: str, chunk_text: str) -> str:
    """What is embedded: the label, a blank line, and the chunk exactly as stored."""
    return f"{label}\n\n{chunk_text}"
