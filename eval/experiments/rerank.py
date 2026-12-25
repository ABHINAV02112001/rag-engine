"""Reranking: put the best vector-search candidates in a better order with a cross-encoder.

The settings are the ones fixed in eval/notes/retrieval.md for row 6, and are not tuned:

* model: BAAI/bge-reranker-base, pinned to one commit, on the CPU, read from the local
  Hugging Face cache (it is never downloaded behind your back);
* candidates: the 30 closest chunks of plain vector search (``vector.search``, unchanged);
* each chunk is scored on its first and its last window of passage tokens, and keeps the higher
  score. The model reads at most 512 tokens, and that limit covers the question, the window and
  the 4 special tokens a pair gets (<s> question </s></s> passage </s>), counted with the
  model's own tokenizer. A chunk that fits is scored once. A long chunk may leave tokens in the
  middle unseen: a known limit of the rule;
* the final list is the 5 best by raw model score, ties broken by chunk id.

torch and transformers are imported only when the real model is loaded, so importing this module
costs nothing and works without the optional ``reranker`` dependency group.

Nothing here prints or logs chunk text or the question.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from sqlalchemy.orm import Session

from src.common.interfaces import Reranker
from src.retrieval.vector import SearchHit, search

MODEL_NAME = "BAAI/bge-reranker-base"
MODEL_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
CANDIDATES = 30
TOP_K = 5
MAX_LENGTH = 512  # tokens the model reads: question + window + special tokens
SPECIAL_TOKENS = 4  # <s> question </s></s> passage </s>
BATCH_SIZE = 16  # pairs per forward pass: speed and memory only, it does not change a score


class RerankerUnavailable(Exception):
    """The reranker cannot be loaded. The message never contains text."""


def plan_windows(
    question_tokens: int,
    passage_tokens: int,
    *,
    max_length: int = MAX_LENGTH,
    special_tokens: int = SPECIAL_TOKENS,
) -> list[tuple[int, int]]:
    """The (start, end) token ranges of a passage to score: one if it fits, else first and last.

    A window holds at most ``max_length - special_tokens - question_tokens`` passage tokens, so
    the pair of question and window never goes over ``max_length`` once the special tokens are
    added.
    """
    capacity = max_length - special_tokens - question_tokens
    if capacity < 1:
        raise ValueError("the question is too long: it leaves no room for the passage")
    if passage_tokens <= capacity:
        return [(0, passage_tokens)]
    return [(0, capacity), (passage_tokens - capacity, passage_tokens)]


class TokenEncoder(Protocol):
    """Turns text into token ids with no special tokens added. A Hugging Face tokenizer does."""

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


class PairScorer(Protocol):
    """Scores (question tokens, window tokens) pairs, special tokens not yet added."""

    def score_pairs(self, pairs: Sequence[tuple[Sequence[int], Sequence[int]]]) -> list[float]: ...


class WindowedReranker:
    """A ``Reranker`` that cuts each passage into windows and scores them with a ``PairScorer``."""

    def __init__(
        self,
        tokenizer: TokenEncoder,
        scorer: PairScorer,
        *,
        max_length: int = MAX_LENGTH,
        special_tokens: int = SPECIAL_TOKENS,
    ) -> None:
        self._tokenizer = tokenizer
        self._scorer = scorer
        self._max_length = max_length
        self._special_tokens = special_tokens

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        passages = list(passages)
        if not passages:
            return []
        question_ids = self._tokenizer.encode(question, add_special_tokens=False)
        pairs: list[tuple[list[int], list[int]]] = []
        owner: list[int] = []  # which passage each pair belongs to
        for index, text in enumerate(passages):
            ids = self._tokenizer.encode(text, add_special_tokens=False)
            windows = plan_windows(
                len(question_ids),
                len(ids),
                max_length=self._max_length,
                special_tokens=self._special_tokens,
            )
            for start, end in windows:
                pairs.append((question_ids, ids[start:end]))
                owner.append(index)
        window_scores = self._scorer.score_pairs(pairs)
        if len(window_scores) != len(pairs):
            raise ValueError("the scorer must return one score per pair")
        best = [-math.inf] * len(passages)
        for index, value in zip(owner, window_scores, strict=True):
            best[index] = max(best[index], value)  # the higher window score wins
        return best


class BgeScorer:
    """Scores pairs with a sequence-classification model (BGE reranker): one logit per pair."""

    def __init__(
        self,
        model: Any,
        *,
        cls_id: int,
        sep_id: int,
        pad_id: int,
        batch_size: int = BATCH_SIZE,
        max_length: int = MAX_LENGTH,
    ) -> None:
        self._model = model
        self._cls_id, self._sep_id, self._pad_id = cls_id, sep_id, pad_id
        self._batch_size = batch_size
        self._max_length = max_length

    def score_pairs(self, pairs: Sequence[tuple[Sequence[int], Sequence[int]]]) -> list[float]:
        import torch

        rows = []
        for question, window in pairs:
            ids = [self._cls_id, *question, self._sep_id, self._sep_id, *window, self._sep_id]
            if len(ids) > self._max_length:
                raise ValueError("a pair is longer than the model can read")
            rows.append(ids)
        scores = [0.0] * len(rows)
        longest_first = sorted(range(len(rows)), key=lambda i: -len(rows[i]))  # less padding
        with torch.inference_mode():
            for start in range(0, len(longest_first), self._batch_size):
                batch = longest_first[start : start + self._batch_size]
                width = max(len(rows[i]) for i in batch)
                input_ids = torch.full((len(batch), width), self._pad_id, dtype=torch.long)
                attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
                for row, i in enumerate(batch):
                    input_ids[row, : len(rows[i])] = torch.tensor(rows[i], dtype=torch.long)
                    attention_mask[row, : len(rows[i])] = 1
                logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits
                for i, value in zip(batch, logits[:, 0].tolist(), strict=True):
                    scores[i] = float(value)
        return scores


def load_bge_reranker(*, local_files_only: bool = True) -> WindowedReranker:
    """Load the pinned model on the CPU. By default only from the local cache, never the network."""
    try:
        import torch  # noqa: F401  (checked here so the error names the missing group)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        raise RerankerUnavailable(
            "torch and transformers are not installed: run uv sync --inexact --group reranker"
        ) from None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, local_files_only=local_files_only
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, local_files_only=local_files_only
        )
    except OSError:
        raise RerankerUnavailable(
            f"{MODEL_NAME} at revision {MODEL_REVISION} is not in the local Hugging Face cache. "
            'Download it once (about 1.1 GB) with: python -c "from huggingface_hub import '
            f"snapshot_download; snapshot_download('{MODEL_NAME}', revision='{MODEL_REVISION}')\""
        ) from None
    model.eval()  # inference only: no dropout
    # Passages are cut into windows by plan_windows, not by the tokenizer. Raising this silences
    # the tokenizer's "longer than the maximum length" warning and changes nothing else.
    tokenizer.model_max_length = 1_000_000
    scorer = BgeScorer(
        model,
        cls_id=tokenizer.cls_token_id,
        sep_id=tokenizer.sep_token_id,
        pad_id=tokenizer.pad_token_id,
    )
    return WindowedReranker(tokenizer, scorer)


def rerank_hits(
    reranker: Reranker, question: str, candidates: Sequence[SearchHit], k: int = TOP_K
) -> list[SearchHit]:
    """The ``k`` candidates with the best scores, ranked 1..k. Equal scores: smaller chunk id."""
    if not candidates:
        return []
    scores = reranker.score(question, [c.text for c in candidates])
    if len(scores) != len(candidates):
        raise ValueError("the reranker must return one score per candidate")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("the reranker returned a score that is not a finite number")
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].chunk_id))
    return [replace(candidates[i], rank=rank) for rank, i in enumerate(order[:k], start=1)]


@dataclass(frozen=True)
class RerankResult:
    hits: list[SearchHit]  # the final list, ranked 1..k
    seconds: float  # the time of the reranking step alone: vector search is not included
    candidates: int  # how many chunks the reranker was asked to score


def rerank_search(
    session: Session,
    *,
    reranker: Reranker,
    workspace_id: str,
    question: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    k: int = TOP_K,
    candidates: int = CANDIDATES,
) -> RerankResult:
    """Vector search for ``candidates`` chunks, then keep the ``k`` the reranker likes best."""
    if not workspace_id:
        raise ValueError("workspace_id is required")
    if not embedding_model:
        raise ValueError("embedding_model is required")
    if not question.strip():
        raise ValueError("the question is empty")
    if k < 1 or candidates < 1:
        raise ValueError("k and candidates must be at least 1")
    found = search(
        session,
        workspace_id=workspace_id,
        query_embedding=query_embedding,
        embedding_model=embedding_model,
        k=candidates,
    )
    started = time.perf_counter()
    hits = rerank_hits(reranker, question, found, k)
    return RerankResult(hits, time.perf_counter() - started, len(found))
