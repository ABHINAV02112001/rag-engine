"""Turn text into vectors with OpenAI's embedding model.

Limits, from the documentation of OpenAI's Python library: at most 8,192 tokens per text, 2,048
texts and 300,000 tokens per request, and no empty text. We stay far below them: at most 100
texts and 100,000 tokens per request.

This is the only place that sends document text to OpenAI for embedding. It never prints or logs
text, and error messages carry only the kind of error and the HTTP status, never the server's
message (which can echo request details).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI
from pydantic import SecretStr

from src.common.models import EMBEDDING_DIMENSIONS
from src.ingestion.chunking import EMBEDDING_MODEL

MAX_TEXTS_PER_REQUEST = 100
MAX_TOKENS_PER_REQUEST = 100_000
MAX_TOKENS_PER_TEXT = 8_192


@dataclass(frozen=True)
class EmbeddingModel:
    """One way of making vectors: what is stored, what is asked of OpenAI, and what it costs."""

    name: str  # stored with every vector (chunks.embedding_model, the cache key)
    api_name: str  # sent to OpenAI as ``model``
    dimensions: int | None  # sent as ``dimensions``; None means the setting is not sent at all
    price_per_million: float  # dollars per million tokens
    # The stored name of the model that embeds the QUESTIONS searched against these vectors.
    # None means the model itself. The labelled variant (row 8) changes only what is put in
    # front of a chunk, so its questions are embedded with the plain small model.
    question_model: str | None = None

    @property
    def questions_with(self) -> str:
        return self.question_model or self.name


# Prices are from OpenAI's pricing page (small 2026-11-27, large 2026-12-01). The large model is
# asked for 1,536 numbers, which is the width of the vector column, and its stored name says so.
SMALL = EmbeddingModel(EMBEDDING_MODEL, "text-embedding-3-small", None, 0.02)
# LARGE and META are kept only to reproduce rows 7 and 8 (dropped). The app uses SMALL.
LARGE = EmbeddingModel("text-embedding-3-large@1536", "text-embedding-3-large", 1536, 0.13)
# Row 8: the same model and the same request as the small model, but the vectors are of a chunk
# with its document's label in front (eval/labels.py), so they are stored under their own name.
META = EmbeddingModel(
    f"{EMBEDDING_MODEL}+meta-v1",
    "text-embedding-3-small",
    None,
    0.02,
    question_model=EMBEDDING_MODEL,
)
EMBEDDING_MODELS: dict[str, EmbeddingModel] = {m.name: m for m in (SMALL, LARGE, META)}
LARGE_EMBEDDING_MODEL = LARGE.name
META_EMBEDDING_MODEL = META.name
EMBEDDING_PRICE_PER_MILLION = SMALL.price_per_million  # of the default model


def embedding_model(name: str) -> EmbeddingModel:
    """The description of a stored model name. Unknown names are an error, not a guess."""
    try:
        return EMBEDDING_MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown embedding model {name!r}; known: {sorted(EMBEDDING_MODELS)}"
        ) from None


class EmbeddingError(Exception):
    """Embedding failed. The message never contains text or keys."""


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]  # one per input text, in the same order
    billed_tokens: int  # the token count OpenAI reports it charged for


class Embedder(Protocol):
    """Anything that can embed one request's worth of texts. Tests use a fake."""

    model: str

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult: ...


def cost_usd(tokens: int, model: str = EMBEDDING_MODEL) -> float:
    """Dollars for ``tokens`` with a stored model name (the small model unless told otherwise)."""
    return tokens * embedding_model(model).price_per_million / 1_000_000


def make_batches(
    token_counts: Sequence[int],
    max_texts: int = MAX_TEXTS_PER_REQUEST,
    max_tokens: int = MAX_TOKENS_PER_REQUEST,
) -> list[list[int]]:
    """Group text positions into requests that respect both limits, keeping their order."""
    batches: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for position, tokens in enumerate(token_counts):
        if tokens > MAX_TOKENS_PER_TEXT:
            raise ValueError("a text is longer than the embedding model accepts")
        if current and (len(current) >= max_texts or current_tokens + tokens > max_tokens):
            batches.append(current)
            current, current_tokens = [], 0
        current.append(position)
        current_tokens += tokens
    if current:
        batches.append(current)
    return batches


def embed_texts(
    embedder: Embedder,
    texts: Sequence[str],
    token_counts: Sequence[int],
    *,
    before_request=None,
) -> EmbeddingResult:
    """Embed many texts, in as many requests as the limits need. Order is preserved.

    ``before_request(tokens_so_far)`` is called before each request with the estimated tokens
    of this call including the request about to be sent, so a caller can stop the run (by
    raising) before more money is spent.

    If anything fails part-way, the exception carries a ``billed_tokens`` attribute: the tokens
    of the requests that already succeeded, which were paid for even though the call failed.
    """
    if len(texts) != len(token_counts):
        raise ValueError("texts and token_counts must have the same length")
    if any(not t.strip() for t in texts):
        raise ValueError("empty text cannot be embedded")

    vectors: list[list[float]] = []
    billed = 0
    sent = 0
    try:
        for positions in make_batches(token_counts):
            sent += sum(token_counts[p] for p in positions)
            if before_request is not None:
                before_request(sent)
            result = embedder.embed_batch([texts[p] for p in positions])
            billed += result.billed_tokens  # paid for, whatever happens next
            if len(result.vectors) != len(positions):
                raise EmbeddingError("the model returned the wrong number of vectors")
            vectors.extend(result.vectors)
    except Exception as exc:
        exc.billed_tokens = billed  # type: ignore[attr-defined]
        raise
    return EmbeddingResult(vectors=vectors, billed_tokens=billed)


class OpenAIEmbedder:
    """Embeds with OpenAI. The key stays wrapped until it is handed to the client."""

    def __init__(
        self, api_key: SecretStr, model: str = EMBEDDING_MODEL, max_retries: int = 6
    ) -> None:
        """``max_retries`` is how often the library itself retries a failed request. The ingest
        command keeps the default; the web app passes 0, so a failed request is never sent
        again (and never paid for twice) without the visitor knowing."""
        self._spec = embedding_model(model)  # refuses an unknown name before a client is built
        self.model = self._spec.name  # the name stored with every vector
        # The model names the API's replies report, in the order first seen, for the record.
        self.reported_models: list[str] = []
        # The library retries rate-limit and server errors with growing waits by itself.
        self._client = OpenAI(
            api_key=api_key.get_secret_value(), max_retries=max_retries, timeout=120.0
        )

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult:
        request: dict[str, object] = {
            "model": self._spec.api_name,
            "input": list(texts),
            "encoding_format": "float",
        }
        if self._spec.dimensions is not None:  # the small model never gets this setting
            request["dimensions"] = self._spec.dimensions
        try:
            response = self._client.embeddings.create(**request)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            suffix = f" (status {status})" if status else ""
            raise EmbeddingError(
                f"embedding request failed: {type(exc).__name__}{suffix}"
            ) from None

        reported = getattr(response, "model", None)
        if isinstance(reported, str) and reported not in self.reported_models:
            self.reported_models.append(reported)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if len(vectors) != len(texts):
            raise EmbeddingError("the model returned the wrong number of vectors")
        for vector in vectors:
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise EmbeddingError(f"a vector does not have {EMBEDDING_DIMENSIONS} numbers")
            if not all(math.isfinite(x) for x in vector):
                raise EmbeddingError("a vector contains a value that is not a finite number")
        return EmbeddingResult(vectors=vectors, billed_tokens=int(response.usage.total_tokens))
