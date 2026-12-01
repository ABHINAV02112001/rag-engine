import math

import pytest
from sqlalchemy.orm import Session

from src.common.models import EMBEDDING_DIMENSIONS, Chunk, Document
from src.retrieval.vector import SearchHit, as_retrieved, search

MODEL = "model-a"


def unit(index: int, sign: float = 1.0) -> list[float]:
    """A vector with a single non-zero number: easy to reason about cosine distance."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[index] = sign
    return vector


def blend(a: int, b: int, weight_a: float) -> list[float]:
    """A unit-length vector pointing between axes a and b."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[a] = weight_a
    vector[b] = math.sqrt(1 - weight_a**2)
    return vector


def store(
    session: Session,
    *,
    workspace: str = "w1",
    document: str = "doc",
    chunks: list[tuple[list[float], list[int], str]],
    model: str = MODEL,
    source_format: str = "pdf",
    sections: list[list[str] | None] | None = None,
) -> None:
    """Save a document with chunks given as (vector, pages, text).

    ``sections`` gives each chunk its section path (None for no section), for formats that are
    cited by section instead of page."""
    row = session.query(Document).filter_by(workspace_id=workspace, name=document).one_or_none()
    if row is None:
        row = Document(
            workspace_id=workspace,
            name=document,
            file_sha256="x",
            page_count=9,
            parser="test",
            source_format=source_format,
        )
        session.add(row)
        session.flush()
    start = session.query(Chunk).filter_by(document_id=row.id, embedding_model=model).count()
    for i, (vector, pages, text) in enumerate(chunks, start=start):
        session.add(
            Chunk(
                workspace_id=workspace,
                document_id=row.id,
                chunk_index=i,
                text=text,
                token_count=3,
                pages=pages,
                embedding=vector,
                embedding_model=model,
                section=sections[i - start] if sections else None,
            )
        )
    session.commit()


def query(session: Session, vector: list[float], **kwargs) -> list[SearchHit]:
    kwargs.setdefault("workspace_id", "w1")
    kwargs.setdefault("embedding_model", MODEL)
    return search(session, query_embedding=vector, **kwargs)


# --- ordering -----------------------------------------------------------------------------


def test_results_come_back_closest_first_with_exact_cosine_distances(session: Session) -> None:
    store(
        session,
        chunks=[
            (unit(2), [30], "orthogonal"),  # distance 1
            (unit(0, -1), [40], "opposite"),  # distance 2
            (unit(0), [10], "identical"),  # distance 0
            (blend(0, 1, 0.6), [20], "between"),  # cosine 0.6, distance 0.4
        ],
    )
    hits = query(session, unit(0), k=10)
    assert [h.text for h in hits] == ["identical", "between", "orthogonal", "opposite"]
    assert [h.rank for h in hits] == [1, 2, 3, 4]
    assert [h.distance for h in hits] == pytest.approx([0.0, 0.4, 1.0, 2.0], abs=1e-6)


def test_a_hit_carries_the_document_name_pages_and_text(session: Session) -> None:
    store(session, document="WALMART_2019_10K", chunks=[(unit(0), [4, 5], "the text")])
    (hit,) = query(session, unit(0))
    assert hit.document == "WALMART_2019_10K"
    assert hit.pages == (4, 5)
    assert hit.text == "the text"
    assert isinstance(hit.chunk_id, int) and hit.rank == 1


def test_only_k_results_are_returned(session: Session) -> None:
    store(
        session,
        chunks=[(blend(0, 1, w), [i + 1], f"c{i}") for i, w in enumerate([0.9, 0.8, 0.7, 0.6])],
    )
    assert [h.text for h in query(session, unit(0), k=2)] == ["c0", "c1"]


def test_fewer_chunks_than_k_returns_them_all(session: Session) -> None:
    store(session, chunks=[(unit(0), [1], "only one")])
    assert len(query(session, unit(0), k=5)) == 1


def test_ties_are_broken_by_insertion_order_every_time(session: Session) -> None:
    store(
        session, chunks=[(unit(0), [1], "first"), (unit(0), [2], "second"), (unit(0), [3], "third")]
    )
    runs = [[h.text for h in query(session, unit(0), k=3)] for _ in range(3)]
    assert runs == [["first", "second", "third"]] * 3


def test_results_span_several_documents_of_one_workspace(session: Session) -> None:
    store(session, document="a", chunks=[(blend(0, 1, 0.9), [1], "from a")])
    store(session, document="b", chunks=[(unit(0), [2], "from b")])
    assert [(h.document, h.text) for h in query(session, unit(0))] == [
        ("b", "from b"),
        ("a", "from a"),
    ]


# --- the workspace and model filters ------------------------------------------------------


def test_a_search_never_returns_another_workspaces_chunks(session: Session) -> None:
    store(session, workspace="w1", document="same", chunks=[(blend(0, 1, 0.5), [1], "mine")])
    store(session, workspace="w2", document="same", chunks=[(unit(0), [1], "THEIRS, closer")])
    hits = query(session, unit(0), workspace_id="w1", k=10)
    assert [h.text for h in hits] == ["mine"]
    assert [h.text for h in query(session, unit(0), workspace_id="w2", k=10)] == ["THEIRS, closer"]


def test_an_unknown_workspace_finds_nothing(session: Session) -> None:
    store(session, chunks=[(unit(0), [1], "x")])
    assert query(session, unit(0), workspace_id="nobody") == []


def test_vectors_from_another_embedding_model_are_never_compared(session: Session) -> None:
    store(session, model="model-a", chunks=[(blend(0, 1, 0.5), [1], "made by a")])
    store(session, model="model-b", chunks=[(unit(0), [1], "made by b, closer")])
    assert [h.text for h in query(session, unit(0), embedding_model="model-a")] == ["made by a"]
    assert [h.text for h in query(session, unit(0), embedding_model="model-b")] == [
        "made by b, closer"
    ]
    assert query(session, unit(0), embedding_model="model-c") == []


# --- bad input ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workspace_id": ""},
        {"embedding_model": ""},
        {"k": 0},
        {"k": -1},
    ],
)
def test_bad_arguments_are_rejected(session: Session, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        query(session, unit(0), **kwargs)


def test_a_query_of_the_wrong_size_is_rejected(session: Session) -> None:
    with pytest.raises(ValueError, match="1536"):
        query(session, [0.1, 0.2, 0.3])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_query_with_a_non_finite_number_is_rejected(session: Session, bad: float) -> None:
    vector = unit(0)
    vector[7] = bad
    with pytest.raises(ValueError, match="finite"):
        query(session, vector)


# --- handing results to the evaluation harness --------------------------------------------


def test_converted_hits_keep_their_id_and_text_in_memory_but_not_in_dumps(session: Session) -> None:
    store(session, document="d1", chunks=[(unit(0), [3], "passage text")])
    (hit,) = query(session, unit(0))
    (chunk,) = as_retrieved([hit])
    assert chunk.chunk_id == hit.chunk_id and chunk.text == "passage text"
    dumped = chunk.model_dump()
    assert dumped["chunk_id"] == hit.chunk_id and "text" not in dumped
    assert "passage text" not in chunk.model_dump_json() and "passage text" not in repr(chunk)


def test_hits_convert_to_the_form_the_harness_scores(session: Session) -> None:
    store(session, document="d1", chunks=[(unit(0), [3, 4], "secret text")])
    retrieved = as_retrieved(query(session, unit(0)))
    assert [(c.document, c.pages, c.rank) for c in retrieved] == [("d1", [3, 4], 1)]
    assert "secret text" not in retrieved[0].model_dump_json()


def test_the_converted_hits_work_with_the_recall_metric(session: Session) -> None:
    from eval.metrics import recall_at_k, reciprocal_rank

    store(
        session,
        document="d1",
        chunks=[(blend(0, 1, 0.9), [1], "near"), (unit(0), [7], "closest")],
    )
    retrieved = as_retrieved(query(session, unit(0)))
    assert recall_at_k("d1", [7], retrieved, k=5) == 1.0
    assert reciprocal_rank("d1", [7], retrieved, k=5) == 1.0
    assert recall_at_k("other-doc", [7], retrieved, k=5) == 0.0


# --- sources without pages: the section and the format come back with each hit -------------------


def test_a_hit_from_a_pdf_has_no_section_and_says_it_is_a_pdf(session: Session) -> None:
    store(session, document="REPORT_10K", chunks=[(unit(0), [4], "pdf text")])
    (hit,) = query(session, unit(0))
    assert hit.section == () and hit.source_format == "pdf"


def test_a_hit_from_a_docx_carries_its_section_path_in_order(session: Session) -> None:
    store(
        session,
        document="plan.docx",
        source_format="docx",
        chunks=[(unit(0), [1], "docx text")],
        sections=[["Annual plan", "Résultats 日本語"]],
    )
    (hit,) = query(session, unit(0))
    assert hit.section == ("Annual plan", "Résultats 日本語") and hit.source_format == "docx"
    assert hit.pages == (1,)


@pytest.mark.parametrize("stored", [None, []])
def test_a_missing_or_empty_section_comes_back_as_no_section(session: Session, stored) -> None:
    store(
        session,
        document="notes.md",
        source_format="markdown",
        chunks=[(unit(0), [1], "md text")],
        sections=[stored],
    )
    (hit,) = query(session, unit(0))
    assert hit.section == () and hit.source_format == "markdown"


def test_each_hit_has_the_section_of_its_own_chunk(session: Session) -> None:
    store(
        session,
        document="guide.html",
        source_format="html",
        chunks=[
            (unit(0), [1], "first"),
            (blend(0, 1, 0.8), [1], "second"),
            (unit(2), [1], "third"),
        ],
        sections=[["Guide"], ["Guide", "Step two"], None],
    )
    assert [(h.text, h.section) for h in query(session, unit(0), k=3)] == [
        ("first", ("Guide",)),
        ("second", ("Guide", "Step two")),
        ("third", ()),
    ]


def test_pdf_and_other_formats_are_found_together_in_one_workspace(session: Session) -> None:
    store(session, document="REPORT_10K", chunks=[(unit(0), [9], "from the pdf")])
    store(
        session,
        document="notes.md",
        source_format="markdown",
        chunks=[(blend(0, 1, 0.9), [1], "from the note")],
        sections=[["Notes"]],
    )
    hits = query(session, unit(0))
    assert [(h.document, h.source_format, h.section) for h in hits] == [
        ("REPORT_10K", "pdf", ()),
        ("notes.md", "markdown", ("Notes",)),
    ]


def test_the_workspace_filter_still_applies_to_sources_without_pages(session: Session) -> None:
    for workspace in ("w1", "w2"):
        store(
            session,
            workspace=workspace,
            document="same.md",
            source_format="markdown",
            chunks=[(unit(0), [1], f"text in {workspace}")],
            sections=[[f"Section of {workspace}"]],
        )
    (hit,) = query(session, unit(0), workspace_id="w2")
    assert hit.text == "text in w2" and hit.section == ("Section of w2",)


def test_converted_hits_keep_the_section_in_memory_but_not_in_dumps(session: Session) -> None:
    store(
        session,
        document="plan.docx",
        source_format="docx",
        chunks=[(unit(0), [1], "passage")],
        sections=[["SECRET-HEADING", "Detail"]],
    )
    (chunk,) = as_retrieved(query(session, unit(0)))
    assert chunk.section == ["SECRET-HEADING", "Detail"]
    assert "section" not in chunk.model_dump() and "SECRET-HEADING" not in chunk.model_dump_json()
    assert "SECRET-HEADING" not in repr(chunk)


def test_converted_pdf_hits_dump_exactly_as_before(session: Session) -> None:
    store(session, document="d1", chunks=[(unit(0), [3, 4], "text")])
    (chunk,) = as_retrieved(query(session, unit(0)))
    assert set(chunk.model_dump()) == {"document", "pages", "rank", "chunk_id"}
