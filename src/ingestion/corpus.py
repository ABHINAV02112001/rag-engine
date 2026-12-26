"""Which PDFs belong to which evaluation workspace. Kept to load the 87 documents behind the
197 evaluation questions; the app does not use it.

The two question sets under eval/ each list their source documents in a ``documents`` section.
This module reads that list. It does not import anything from ``eval``.

  eval-golden        the 3 documents behind the golden set
  eval-financebench  the 84 company filings behind the FinanceBench questions
"""

import json
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

CORPORA = {
    "eval-golden": REPO_ROOT / "eval" / "golden_set_v0.json",
    "eval-financebench": REPO_ROOT / "eval" / "financebench_open_v0.json",
}


@dataclass(frozen=True)
class CorpusDocument:
    workspace: str
    document: str  # the id the questions use for this document
    path: Path  # where the PDF lives on this computer


def load_corpus(workspaces: list[str] | None = None) -> list[CorpusDocument]:
    """List the documents of the chosen workspaces (all of them by default)."""
    chosen = workspaces or list(CORPORA)
    unknown = [w for w in chosen if w not in CORPORA]
    if unknown:
        raise ValueError(f"unknown workspace {unknown[0]!r}; choose from {sorted(CORPORA)}")

    documents: list[CorpusDocument] = []
    for workspace in chosen:
        raw = json.loads(CORPORA[workspace].read_text(encoding="utf-8"))
        for doc_id, info in sorted(raw["documents"].items()):
            path = (REPO_ROOT / info["file"]).resolve()
            if DATA_DIR.resolve() not in path.parents:
                raise ValueError(f"{doc_id}: file must be inside data/")
            documents.append(CorpusDocument(workspace=workspace, document=doc_id, path=path))
    return documents
