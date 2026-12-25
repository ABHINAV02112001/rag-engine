"""Re-embed the stored chunks of the two evaluation workspaces with the large model (row 7).

``uv run python -m eval.reembed`` is a free dry run. It reads the database and prints what each
paid step would embed and cost, and sends and writes nothing. The paid steps are separate, need
``--yes``, and stop at the caps fixed in eval/notes/retrieval.md:

* ``--pilot --yes``: only the golden workspace (cap $0.02), then **it stops for your approval**
  after checking its own vectors, billing, rows and cache;
* ``--chunks --yes``: the rest (cap $1.60 for the whole chunk step, earlier spend included);
  refused until the golden pilot is finished;
* ``--questions --yes``: the 197 question vectors (cap $0.005).

``--variant meta`` runs row 8 instead of row 7: the same machinery, but what is embedded is the
document's label (eval/labels.py), a blank line and the chunk, and what is stored is the chunk
alone, under the name text-embedding-3-small+meta-v1. Caps $0.01 for the pilot and $0.26 for the
whole chunk step, and no question step: its questions are the baseline's stored vectors.

What it does to the data. The chunks already stored for the small model are copied: the same
document, chunk number, text, token count, pages and section, under the stored name
``text-embedding-3-large@1536``, with a vector made by the large model from exactly the stored
text. Rows are only ever inserted: no row is updated or deleted, so the small model's rows are the
same before and after (a fingerprint of them is compared at the end of every paid step). Nothing
is parsed or chunked again. Only the two evaluation workspaces are touched.

Every request's vectors are saved to the embedding cache and stored as soon as the request
succeeds, so a stop (a cap, an error, the machine) loses nothing: a rerun finds what exists and
sends only the rest. A vector that is not 1,536 finite numbers of length 1 (within 0.01) is
refused before it is cached or stored.

Nothing here prints or logs chunk text or question text: counts, names and dollars only. A line
per paid step goes to ``reembed_log.jsonl`` in eval/results (git-ignored).
"""

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import exists, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, aliased, sessionmaker

from eval.datasets import DATASET_FILES, load_datasets
from eval.labels import embedded_text, label_for
from eval.run import RESULTS_DIR, plan_question_vectors
from src.common.config import get_settings
from src.common.db import make_engine, make_session_factory
from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document
from src.ingestion.cache import EmbeddingCache, embed_with_cache, text_sha256
from src.ingestion.chunking import EMBEDDING_MODEL, TiktokenEncoder
from src.ingestion.embedder import (
    LARGE_EMBEDDING_MODEL,
    MAX_TEXTS_PER_REQUEST,
    META_EMBEDDING_MODEL,
    EmbeddingError,
    EmbeddingResult,
    OpenAIEmbedder,
    cost_usd,
    embedding_model,
    make_batches,
)

SOURCE_MODEL = EMBEDDING_MODEL  # whose stored chunks are copied
TARGET_MODEL = LARGE_EMBEDDING_MODEL  # the stored name of the new vectors
WORKSPACES = ("eval-golden", "eval-financebench")  # the golden pilot first
PILOT_WORKSPACE = "eval-golden"
# Caps in dollars, fixed in eval/notes/retrieval.md before any run. Read at run time, not copied.
PILOT_CAP_USD = 0.02
CHUNKS_CAP_USD = 1.60
QUESTIONS_CAP_USD = 0.005
# Row 8 (the labelled variant): no question step, so no questions cap.
META_PILOT_CAP_USD = 0.01
META_CHUNKS_CAP_USD = 0.26
NORM_TOLERANCE = 0.01  # a vector's length must be within this of 1
BILLED_TOLERANCE = 0.01  # billed tokens must be within this share of the stored counts
PRICE_READ_ON = "2026-12-01"  # when the price in src/ingestion/embedder.py was read
LOG_NAME = "reembed_log.jsonl"


class CapReached(Exception):
    """The next request would take the spending past the cap. Nothing was sent for it."""


# --- vectors are checked before they are cached or stored --------------------------------------


class CheckedEmbedder:
    """Wraps an embedder and refuses a vector that is not 1,536 finite numbers of length 1.

    The check runs inside the embedder, so a refused vector never reaches the embedding cache or
    the database. The tokens of a refused request were still billed: ``wasted_tokens`` keeps them.
    """

    def __init__(self, inner: Any, tolerance: float | None = None) -> None:
        self._inner = inner
        self._tolerance = NORM_TOLERANCE if tolerance is None else tolerance
        self.wasted_tokens = 0

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def reported_models(self) -> list[str]:
        return list(getattr(self._inner, "reported_models", []))

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult:
        result = self._inner.embed_batch(texts)
        for vector in result.vectors:
            problem = self._problem(vector)
            if problem:
                self.wasted_tokens += result.billed_tokens
                raise EmbeddingError(problem)
        return result

    def _problem(self, vector: Sequence[float]) -> str | None:
        if len(vector) != EMBEDDING_DIMENSIONS:
            return f"a vector has {len(vector)} numbers, not {EMBEDDING_DIMENSIONS}"
        if not all(math.isfinite(x) for x in vector):
            return "a vector contains a value that is not a finite number"
        length = math.sqrt(sum(x * x for x in vector))
        if abs(length - 1.0) > self._tolerance:
            return f"a vector has a length of {length:.3f}, not 1 (within {self._tolerance})"
        return None


# --- what is stored, and what is missing -------------------------------------------------------


@dataclass(frozen=True)
class MissingChunk:
    document_id: int
    chunk_index: int
    text: str
    token_count: int
    pages: tuple[int, ...]
    section: tuple[str, ...] | None
    document: str = ""  # the stored name of the document: what a label is made from


@dataclass(frozen=True)
class Variant:
    """What a run embeds and stores: the name of the new rows, what is sent, and the caps."""

    key: str  # "large" (row 7) or "meta" (row 8)
    name: str  # the stored name of the new rows
    # (pilot cap, whole chunk step cap, questions cap or None when there is no question step),
    # read when used so that a cap changed at run time is honoured.
    caps: Callable[[], tuple[float, float, float | None]]
    sends_label: bool = False  # True: the document's label goes in front of every chunk

    def text_for(self, chunk: MissingChunk) -> str:
        """What is embedded for a chunk. The stored text is never this: it is ``chunk.text``."""
        if not self.sends_label:
            return chunk.text
        return embedded_text(label_for(chunk.document), chunk.text)

    @property
    def command(self) -> str:
        return "python -m eval.reembed" + ("" if self.key == "large" else f" --variant {self.key}")


LARGE_VARIANT = Variant(
    "large", TARGET_MODEL, lambda: (PILOT_CAP_USD, CHUNKS_CAP_USD, QUESTIONS_CAP_USD)
)
META_VARIANT = Variant(
    "meta",
    META_EMBEDDING_MODEL,
    lambda: (META_PILOT_CAP_USD, META_CHUNKS_CAP_USD, None),
    sends_label=True,
)
VARIANTS = {"large": LARGE_VARIANT, "meta": META_VARIANT}


def _variant(variant: Variant | None) -> Variant:
    return variant or LARGE_VARIANT  # row 7's behaviour is the default


def embedded_texts(
    chunks: Sequence[MissingChunk], variant: Variant | None
) -> tuple[list[str], list[int]]:
    """The exact text to embed for each chunk, and its token count.

    Row 7 sends the chunk as stored, so its count is the one stored with it. Row 8 sends the label
    too, so its tokens are counted on the exact text that is sent.
    """
    v = _variant(variant)
    texts = [v.text_for(c) for c in chunks]
    if not v.sends_label:
        return texts, [c.token_count for c in chunks]
    encoder = TiktokenEncoder()
    return texts, [len(encoder.encode(t)) for t in texts]


def missing_chunks(
    sessions: sessionmaker[Session], workspace: str, variant: Variant | None = None
) -> list[MissingChunk]:
    """The small model's chunks of a workspace that have no twin yet under the variant's name."""
    v = _variant(variant)
    small, twin_row = aliased(Chunk), aliased(Chunk)
    twin = exists().where(
        twin_row.document_id == small.document_id,
        twin_row.chunk_index == small.chunk_index,
        twin_row.embedding_model == v.name,
    )
    query = (
        select(
            small.document_id,
            small.chunk_index,
            small.text,
            small.token_count,
            small.pages,
            small.section,
            Document.name.label("document_name"),
        )
        .join(Document, Document.id == small.document_id)
        .where(small.workspace_id == workspace, small.embedding_model == SOURCE_MODEL, ~twin)
        .order_by(small.document_id, small.chunk_index)
    )
    with sessions() as session:
        return [
            MissingChunk(
                r.document_id,
                r.chunk_index,
                r.text,
                r.token_count,
                tuple(r.pages),
                None if r.section is None else tuple(r.section),
                r.document_name,
            )
            for r in session.execute(query)
        ]


def _count_rows(sessions: sessionmaker[Session], workspace: str, model: str) -> int:
    with sessions() as session:
        return session.scalar(
            select(func.count())
            .select_from(Chunk)
            .where(Chunk.workspace_id == workspace, Chunk.embedding_model == model)
        )


@dataclass(frozen=True)
class WorkspacePlan:
    workspace: str
    small_rows: int
    large_rows: int  # rows under the variant's name (the large model's, or the labelled ones)
    missing: int  # small chunks without a twin
    reused: int  # of those, how many need no request (their vector is already in the cache)
    tokens_to_send: int
    model: str = TARGET_MODEL

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.tokens_to_send, self.model)


def plan_workspace(
    sessions: sessionmaker[Session],
    cache: EmbeddingCache,
    workspace: str,
    variant: Variant | None = None,
) -> WorkspacePlan:
    """Count what is stored and what a run would still send. Reads only."""
    v = _variant(variant)
    todo = missing_chunks(sessions, workspace, v)
    texts, counts = embedded_texts(todo, v)
    plan = cache.plan(workspace, v.name, texts, counts)
    return WorkspacePlan(
        workspace=workspace,
        small_rows=_count_rows(sessions, workspace, SOURCE_MODEL),
        large_rows=_count_rows(sessions, workspace, v.name),
        missing=len(todo),
        reused=plan.reused_chunks,
        tokens_to_send=sum(counts) - plan.saved_tokens,
        model=v.name,
    )


def plan_all(
    sessions: sessionmaker[Session], cache: EmbeddingCache, variant: Variant | None = None
) -> list[WorkspacePlan]:
    return [plan_workspace(sessions, cache, w, variant) for w in WORKSPACES]


def large_tokens(sessions: sessionmaker[Session], variant: Variant | None = None) -> int:
    """Tokens of the variant's rows in the two workspaces: what earlier steps have spent.

    For the large model that is the stored token counts. For the labelled variant the label of each
    document was sent with each of its chunks too, so it is counted on top.
    """
    v = _variant(variant)
    if not v.sends_label:
        with sessions() as session:
            return int(
                session.scalar(
                    select(func.coalesce(func.sum(Chunk.token_count), 0)).where(
                        Chunk.workspace_id.in_(WORKSPACES), Chunk.embedding_model == v.name
                    )
                )
            )
    encoder = TiktokenEncoder()
    with sessions() as session:
        rows = session.execute(
            select(Document.name, func.count(), func.sum(Chunk.token_count))
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.workspace_id.in_(WORKSPACES), Chunk.embedding_model == v.name)
            .group_by(Document.name)
        ).all()
    return int(
        sum(
            chunks_stored_tokens + n * len(encoder.encode(embedded_text(label_for(name), "")))
            for name, n, chunks_stored_tokens in rows
        )
    )


def small_fingerprint(sessions: sessionmaker[Session]) -> tuple[int, str]:
    """Row count and a hash of every column of the small model's rows in the two workspaces."""
    with sessions() as session:
        count, digest = session.execute(
            text(
                "SELECT count(*), md5(coalesce(string_agg(md5(c::text), '' ORDER BY c.id), '')) "
                "FROM chunks c WHERE c.workspace_id = ANY(:w) AND c.embedding_model = :m"
            ),
            {"w": list(WORKSPACES), "m": SOURCE_MODEL},
        ).one()
    return int(count), str(digest)


# --- the re-embedding itself -------------------------------------------------------------------


@dataclass
class WorkspaceResult:
    workspace: str
    chunks_stored: int = 0
    billed_tokens: int = 0  # includes requests whose vectors were refused
    tokens_expected: int = 0  # tokens of the chunks that needed a request
    reused_chunks: int = 0
    wasted_tokens: int = 0
    stopped_because: str | None = None
    failed: bool = False  # stopped by an error, not by a cap
    processed_hashes: set[str] = field(default_factory=set)
    model: str = TARGET_MODEL

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.billed_tokens, self.model)


def store_rows(
    sessions: sessionmaker[Session],
    workspace: str,
    chunks: Sequence[MissingChunk],
    vectors: Sequence[Sequence[float]],
    model: str | None = None,
) -> int:
    """Insert the twins of these chunks, with the chunk text as stored (never a label).

    A twin that exists is left exactly as it is.
    """
    values = [
        {
            "workspace_id": workspace,
            "document_id": c.document_id,
            "chunk_index": c.chunk_index,
            "text": c.text,
            "token_count": c.token_count,
            "pages": list(c.pages),
            "section": None if c.section is None else list(c.section),
            "embedding": list(v),
            "embedding_model": model or TARGET_MODEL,
        }
        for c, v in zip(chunks, vectors, strict=True)
    ]
    statement = (
        pg_insert(Chunk)
        .values(values)
        .on_conflict_do_nothing(
            index_elements=[Chunk.document_id, Chunk.chunk_index, Chunk.embedding_model]
        )
        .returning(Chunk.id)  # the rows really inserted: the driver's own count is not reliable
    )
    with sessions() as session, session.begin():
        return len(session.execute(statement).all())


def reembed_workspace(
    workspace: str,
    *,
    sessions: sessionmaker[Session],
    embedder: Any,
    cache: EmbeddingCache,
    cap_usd: float,
    base_tokens: int = 0,
    max_texts: int = MAX_TEXTS_PER_REQUEST,
    progress: Callable[[str], None] | None = None,
    variant: Variant | None = None,
) -> WorkspaceResult:
    """Embed and store the twin of every chunk of a workspace that has none yet.

    ``base_tokens`` is what earlier steps already spent: the cap counts it, so a cap on a whole
    step still holds when the work is split over several runs. A request that would pass the cap
    is not sent. Every request is cached and stored before the next one is made.
    """
    v = _variant(variant)
    say = progress or (lambda message: None)
    result = WorkspaceResult(workspace, model=v.name)
    todo = missing_chunks(sessions, workspace, v)
    texts, token_counts = embedded_texts(todo, v)
    by_document: dict[int, list[int]] = {}  # document id -> positions in ``todo``
    for position, chunk in enumerate(todo):
        by_document.setdefault(chunk.document_id, []).append(position)
    wasted_at_start = getattr(embedder, "wasted_tokens", 0)

    def guard(tokens_in_this_call: int) -> None:
        projected = base_tokens + result.billed_tokens + tokens_in_this_call
        if cost_usd(projected, v.name) > cap_usd:
            raise CapReached(
                f"the next request would pass the cost cap of ${cap_usd:.4g} "
                f"({workspace}: {result.chunks_stored:,} of {len(todo):,} chunks stored so far)"
            )

    try:
        for positions_in_document in by_document.values():
            sizes = [token_counts[i] for i in positions_in_document]
            for batch in make_batches(sizes, max_texts=max_texts):
                chosen = [positions_in_document[i] for i in batch]
                part = [todo[i] for i in chosen]
                part_texts = [texts[i] for i in chosen]
                counts = [token_counts[i] for i in chosen]
                try:
                    got = embed_with_cache(
                        embedder,
                        cache,
                        workspace,
                        v.name,
                        part_texts,
                        counts,
                        before_request=guard,
                    )
                except Exception as exc:
                    result.billed_tokens += getattr(exc, "billed_tokens", 0)
                    raise
                result.billed_tokens += got.billed_tokens
                result.tokens_expected += sum(counts) - got.saved_tokens
                result.reused_chunks += got.reused_chunks
                result.processed_hashes.update(text_sha256(t) for t in part_texts)
                result.chunks_stored += store_rows(sessions, workspace, part, got.vectors, v.name)
                say(f"  {workspace}: {result.chunks_stored:,} of {len(todo):,} chunks stored")
    except CapReached as exc:
        result.stopped_because = str(exc)
    except EmbeddingError as exc:
        result.stopped_because = str(exc)
        result.failed = True
    finally:
        result.wasted_tokens = getattr(embedder, "wasted_tokens", 0) - wasted_at_start
        result.billed_tokens += result.wasted_tokens
    return result


# --- the pilot's checks ------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def pilot_checks(
    sessions: sessionmaker[Session],
    cache: EmbeddingCache,
    workspace: str,
    result: WorkspaceResult,
    reported_models: Sequence[str],
    variant: Variant | None = None,
) -> list[Check]:
    """What the pilot must show before anything more is spent."""
    v = _variant(variant)
    kind = "labelled" if v.sends_label else "large"
    checks = []
    small = _count_rows(sessions, workspace, SOURCE_MODEL)
    large = _count_rows(sessions, workspace, v.name)
    checks.append(
        Check(
            f"every chunk has a {kind} row", small == large, f"{large:,} {kind} rows for {small:,}"
        )
    )

    lengths, bad, wrong_size = [], 0, 0
    with sessions() as session:
        stored = session.execute(
            select(Chunk.embedding).where(
                Chunk.workspace_id == workspace, Chunk.embedding_model == v.name
            )
        )
        for (vector,) in stored:
            numbers = [float(x) for x in vector]
            if len(numbers) != EMBEDDING_DIMENSIONS:
                wrong_size += 1
            elif not all(math.isfinite(x) for x in numbers):
                bad += 1
            else:
                lengths.append(math.sqrt(sum(x * x for x in numbers)))
    off = sum(abs(n - 1.0) > NORM_TOLERANCE for n in lengths)
    span = f"lengths {min(lengths):.4f} to {max(lengths):.4f}" if lengths else "no vectors"
    checks.append(
        Check(
            "vectors",
            bool(lengths) and not (bad or wrong_size or off),
            f"{len(lengths):,} vectors of {EMBEDDING_DIMENSIONS} finite numbers, {span}",
        )
    )

    basis = "counted in the texts sent" if v.sends_label else "stored"
    expected = result.tokens_expected
    if expected == 0:
        checks.append(Check("billed tokens", result.billed_tokens == 0, "nothing needed sending"))
    else:
        gap = abs(result.billed_tokens - expected) / expected
        checks.append(
            Check(
                "billed tokens",
                gap <= BILLED_TOLERANCE,
                f"{result.billed_tokens:,} billed, {expected:,} {basis}: {gap:.2%} apart "
                f"(limit {BILLED_TOLERANCE:.0%})",
            )
        )

    found = cache.lookup(workspace, v.name, sorted(result.processed_hashes))
    checks.append(
        Check(
            "cache",
            len(found) == len(result.processed_hashes),
            f"{len(found):,} of {len(result.processed_hashes):,} vectors are in the cache",
        )
    )
    names = ", ".join(reported_models) if reported_models else "not reported"
    checks.append(Check("model name reported by the API", True, names))
    return checks


# --- the steps, the log, the command -----------------------------------------------------------


def money(value: float) -> str:
    return f"${value:.6f}"


def write_log(out_dir: Path, entry: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / LOG_NAME).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def question_plans(cache: EmbeddingCache, model: str = TARGET_MODEL):
    questions = load_datasets(list(DATASET_FILES))
    return questions, plan_question_vectors(questions, cache, TiktokenEncoder(), model)


def document_names(sessions: sessionmaker[Session]) -> list[str]:
    """The stored names of the documents of the two workspaces."""
    with sessions() as session:
        return sorted(
            session.scalars(
                select(Document.name).where(Document.workspace_id.in_(WORKSPACES)).distinct()
            )
        )


def label_problems(sessions: sessionmaker[Session]) -> list[str]:
    """A message for every stored document that has no label (the labelled variant needs one)."""
    problems = []
    for name in document_names(sessions):
        try:
            label_for(name)
        except ValueError as exc:
            problems.append(f"no label for document {name!r}: {exc}")
    return problems


def print_labels(sessions: sessionmaker[Session]) -> None:
    """Every document and the label that would go in front of its chunks. Names only."""
    encoder = TiktokenEncoder()
    names = document_names(sessions)
    sizes = []
    print(f"labels of the {len(names)} documents of the two workspaces:")
    for name in names:
        label = label_for(name)
        sizes.append(len(encoder.encode(embedded_text(label, ""))))
        print(f"  {name}  {label}")
    if sizes:
        print(
            f"label tokens with the blank line: {min(sizes)} to {max(sizes)} per document, "
            f"{sum(sizes) / len(sizes):.1f} on average"
        )


def print_plan(
    sessions: sessionmaker[Session],
    cache: EmbeddingCache,
    heading: str,
    variant: Variant | None = None,
) -> list[WorkspacePlan]:
    v = _variant(variant)
    pilot_cap, chunks_cap, questions_cap = v.caps()
    spec = embedding_model(v.name)
    print(f"{heading}: nothing is sent, nothing is written")
    print(
        f"model: {spec.name} (OpenAI model {spec.api_name}, dimensions {spec.dimensions}), "
        f"${spec.price_per_million} per million tokens (read {PRICE_READ_ON})"
    )
    plans = plan_all(sessions, cache, v)
    print(
        f"{'workspace':<20}{'small rows':>11}{'large rows':>11}{'to embed':>10}"
        f"{'no request':>11}{'tokens to send':>16}{'est. cost':>12}"
    )
    for p in plans:
        print(
            f"{p.workspace:<20}{p.small_rows:>11,}{p.large_rows:>11,}{p.missing:>10,}"
            f"{p.reused:>11,}{p.tokens_to_send:>16,}{money(p.cost_usd):>12}"
        )
    total_tokens = sum(p.tokens_to_send for p in plans)
    total_cost = cost_usd(total_tokens, v.name)
    print(f"{'total':<20}{'':>33}{total_tokens:>16,}{money(total_cost):>12}")
    caps = f"caps: pilot ${pilot_cap:.2f}, chunks ${chunks_cap:.2f}"
    if questions_cap is not None:
        caps += f", questions ${questions_cap:.3f}"
    print(caps)
    pilot = next(p for p in plans if p.workspace == PILOT_WORKSPACE)
    pilot_fits = pilot.cost_usd <= pilot_cap
    spent_before = cost_usd(large_tokens(sessions, v), v.name)
    chunks_fit = spent_before + total_cost <= chunks_cap
    print(
        f"pilot ({PILOT_WORKSPACE} only): {money(pilot.cost_usd)}, "
        f"{'fits' if pilot_fits else 'DOES NOT FIT'} its cap; "
        f"chunks (whole step): {money(spent_before + total_cost)} with {money(spent_before)} "
        f"already stored, {'fits' if chunks_fit else 'DOES NOT FIT'} its cap"
    )
    if v.sends_label:
        print_labels(sessions)
        questions = load_datasets(list(DATASET_FILES))
        _, qplans = question_plans(cache, EMBEDDING_MODEL)
        stored = len(questions) - sum(p.missing for p in qplans)
        print(
            f"questions: {stored} of {len(questions)} small-model question vectors are stored; the "
            "labelled run reuses them and sends nothing for questions"
        )
        return plans
    assert questions_cap is not None
    questions, qplans = question_plans(cache)
    missing = sum(p.missing for p in qplans)
    tokens = sum(p.missing_tokens for p in qplans)
    q_cost = cost_usd(tokens, TARGET_MODEL)
    print(
        f"questions: {missing} of {len(questions)} vectors are not stored yet: {tokens:,} tokens, "
        f"{money(q_cost)} (cap ${questions_cap:.3f}, "
        f"{'fits' if q_cost <= questions_cap else 'DOES NOT FIT'})"
    )
    with sessions() as session:
        all_chunks, all_tokens = session.execute(
            select(func.count(), func.coalesce(func.sum(Chunk.token_count), 0)).where(
                Chunk.embedding_model == SOURCE_MODEL
            )
        ).one()
    print(
        f"for information, every stored document (all workspaces): {all_chunks:,} chunks, "
        f"{all_tokens:,} tokens; with the large model that would cost "
        f"{money(cost_usd(all_tokens, TARGET_MODEL))}, with the small model "
        f"{money(cost_usd(all_tokens, SOURCE_MODEL))}"
    )
    return plans


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-embed the evaluation chunks with the large model (free dry run by default)."
    )
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--pilot", action="store_true", help="embed the golden workspace, then stop")
    step.add_argument("--chunks", action="store_true", help="embed the rest of the chunks")
    step.add_argument("--questions", action="store_true", help="embed the 197 question vectors")
    parser.add_argument(
        "--variant",
        choices=list(VARIANTS),
        default="large",
        help="large: row 7, the large model (the default); meta: row 8, the small model with the "
        "document's label in front of each chunk",
    )
    parser.add_argument("--yes", action="store_true", help="confirm that a paid step may spend")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="where the log goes")
    return parser


def _embedder(variant: Variant | None = None) -> CheckedEmbedder | None:
    settings = get_settings()
    if settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set in .env")
        return None
    return CheckedEmbedder(OpenAIEmbedder(settings.openai_api_key, _variant(variant).name))


def run_chunk_step(
    args: argparse.Namespace,
    sessions: sessionmaker[Session],
    cache: EmbeddingCache,
    variant: Variant | None = None,
) -> int:
    v = _variant(variant)
    kind = "labelled" if v.sends_label else "large"
    step = "pilot" if args.pilot else "chunks"
    workspaces = (PILOT_WORKSPACE,) if args.pilot else WORKSPACES
    if step == "chunks":
        left = len(missing_chunks(sessions, PILOT_WORKSPACE, v))
        if left:
            print(
                f"the pilot is not finished: {PILOT_WORKSPACE} still has {left:,} chunks without "
                f"a {kind} vector. Run {v.command} --pilot --yes first, and look at it."
            )
            return 2
    embedder = _embedder(v)
    if embedder is None:
        return 2
    pilot_cap, chunks_cap, _ = v.caps()
    cap = pilot_cap if step == "pilot" else chunks_cap
    small_before = small_fingerprint(sessions)
    spent_tokens = large_tokens(sessions, v) if step == "chunks" else 0
    results: list[WorkspaceResult] = []
    checks: list[Check] = []
    for workspace in workspaces:
        result = reembed_workspace(
            workspace,
            sessions=sessions,
            embedder=embedder,
            cache=cache,
            cap_usd=cap,
            base_tokens=spent_tokens,
            progress=print,
            variant=v,
        )
        results.append(result)
        spent_tokens += result.billed_tokens
        if step == "pilot":
            checks = pilot_checks(sessions, cache, workspace, result, embedder.reported_models, v)
        if result.stopped_because:
            break

    small_after = small_fingerprint(sessions)
    unchanged = small_before == small_after
    stopped = next((r for r in results if r.stopped_because), None)
    billed = sum(r.billed_tokens for r in results)
    print(
        f"{step}: {sum(r.chunks_stored for r in results):,} chunks stored, "
        f"{billed:,} tokens billed, "
        f"{money(cost_usd(billed, v.name))} (cap ${cap:.2f})"
    )
    print(f"model name the API reported: {', '.join(embedder.reported_models) or 'not reported'}")
    print(
        f"small-model rows unchanged: {'yes' if unchanged else 'NO'} "
        f"({small_after[0]:,} rows, fingerprint {small_after[1][:12]})"
    )
    for c in checks:
        print(f"  {'PASS' if c.ok else 'FAIL'}  {c.name}: {c.detail}")
    plans = plan_all(sessions, cache, v)
    large_total = sum(p.large_rows for p in plans)
    small_total = sum(p.small_rows for p in plans)
    if step == "chunks":
        print(f"large rows now: {large_total:,} of {small_total:,} chunks")

    write_log(
        args.out_dir,
        {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "step": step,
            "variant": v.key,
            "embedding_model": v.name,
            "workspaces": [r.workspace for r in results],
            "chunks_stored": sum(r.chunks_stored for r in results),
            "billed_tokens": billed,
            "cost_usd": round(cost_usd(billed, v.name), 9),
            "cap_usd": cap,
            "reported_models": embedder.reported_models,
            "stopped_because": stopped.stopped_because if stopped else None,
            "small_rows_unchanged": unchanged,
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks],
        },
    )
    if not unchanged:
        print("STOPPED: the small model's rows changed. This must never happen; look at the log.")
        return 1
    if stopped:
        print(f"STOPPED: {stopped.stopped_because}")
        print("Finished work is stored and cached; rerun the same step to continue.")
        return 1 if stopped.failed else 2
    if step == "pilot":
        ok = all(c.ok for c in checks)
        print(
            "PILOT DONE: stop here and look at the checks above. "
            + (
                f"Next, if you approve: {v.command} --chunks --yes"
                if ok
                else "A check FAILED: do not go on."
            )
        )
        return 0 if ok else 2
    return 0 if large_total == small_total else 2


def run_questions_step(
    args: argparse.Namespace, sessions: sessionmaker[Session], cache: EmbeddingCache
) -> int:
    questions, plans = question_plans(cache)
    missing = sum(p.missing for p in plans)
    tokens = sum(p.missing_tokens for p in plans)
    estimate = cost_usd(tokens, TARGET_MODEL)
    if not missing:
        print(f"all {len(questions)} question vectors are already stored: nothing to send")
        return 0
    if estimate > QUESTIONS_CAP_USD:
        print(
            f"stopped: sending {missing} question vectors ({tokens:,} tokens) is estimated at "
            f"{money(estimate)}, over the questions cost cap of ${QUESTIONS_CAP_USD:.3f}. "
            "Nothing was sent."
        )
        return 2
    embedder = _embedder()
    if embedder is None:
        return 2
    billed = 0
    try:
        for p in plans:
            if p.missing:
                bought = embed_with_cache(
                    embedder,
                    cache,
                    p.workspace,
                    TARGET_MODEL,
                    [q.question for q in p.questions],
                    p.token_counts,
                )
                billed += bought.billed_tokens
    except EmbeddingError as exc:
        billed += getattr(exc, "billed_tokens", 0) + embedder.wasted_tokens
        print(f"STOPPED: {exc}. Finished vectors are cached; rerun to continue.")
        return 1
    print(
        f"questions: {missing} vectors stored, {billed:,} tokens billed, "
        f"{money(cost_usd(billed, TARGET_MODEL))} (cap ${QUESTIONS_CAP_USD:.3f})"
    )
    print(f"model name the API reported: {', '.join(embedder.reported_models) or 'not reported'}")
    write_log(
        args.out_dir,
        {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "step": "questions",
            "embedding_model": TARGET_MODEL,
            "vectors_stored": missing,
            "billed_tokens": billed,
            "cost_usd": round(cost_usd(billed, TARGET_MODEL), 9),
            "cap_usd": QUESTIONS_CAP_USD,
            "reported_models": embedder.reported_models,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    v = VARIANTS[args.variant]
    if args.questions and v.caps()[2] is None:
        parser.error(
            f"the {v.key} variant has no question step: its questions are the baseline's stored "
            "small-model vectors"
        )
    sessions = make_session_factory(make_engine())
    cache = EmbeddingCache(sessions)
    if v.sends_label:  # every document needs a label before anything is planned or sent
        problems = label_problems(sessions)
        if problems:
            for problem in problems:
                print(problem)
            print("nothing was sent and nothing was written")
            return 2
    paid = args.pilot or args.chunks or args.questions
    if not paid:
        print_plan(sessions, cache, "RE-EMBEDDING DRY RUN", v)
        print(f"next, if you approve: {v.command} --pilot --yes")
        return 0
    if not args.yes:
        print_plan(sessions, cache, "RE-EMBEDDING PLAN", v)
        print("nothing was sent and nothing was written; add --yes to run this step")
        return 2
    if args.questions:
        return run_questions_step(args, sessions, cache)
    return run_chunk_step(args, sessions, cache, v)


if __name__ == "__main__":
    sys.exit(main())
