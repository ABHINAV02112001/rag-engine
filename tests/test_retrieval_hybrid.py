"""Hybrid search: vector list + keyword list, merged by reciprocal rank fusion.

The settings are the ones fixed in eval/notes/retrieval.md for row 5: lists of 30, constant 60,
final top 5, ties broken by chunk id. Tests that need Postgres use the throwaway database of
conftest.
"""

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from eval.experiments import hybrid
from eval.experiments.hybrid import (
    KEYWORD_LIST_SIZE,
    RRF_CONSTANT,
    TOP_K,
    VECTOR_LIST_SIZE,
    hybrid_search,
    keyword_search,
    keyword_statement,
    reciprocal_rank_fusion,
)
from src.common.models import Chunk
from src.retrieval.vector import search
from tests.test_retrieval_vector import MODEL, blend, unit
from tests.test_retrieval_vector import store as store_chunks

QUERY = unit(0)  # the question vector in every test: axis 0


def ids(hits) -> list[int]:
    return [h.chunk_id for h in hits]


def chunk_ids(session: Session, workspace: str = "w1", model: str = MODEL) -> dict[str, int]:
    """Chunk ids by their text, so a test can name chunks without knowing the numbers."""
    rows = session.execute(
        select(Chunk.text, Chunk.id).where(
            Chunk.workspace_id == workspace, Chunk.embedding_model == model
        )
    )
    return {text_: chunk_id for text_, chunk_id in rows}


# --- the settings fixed in eval/notes/retrieval.md ------------------------------------------------


def test_the_settings_are_the_ones_fixed_before_any_run() -> None:
    assert (VECTOR_LIST_SIZE, KEYWORD_LIST_SIZE, RRF_CONSTANT, TOP_K) == (30, 30, 60, 5)
    assert hybrid.TEXT_SEARCH_CONFIG == "english"


# --- reciprocal rank fusion, with no database -----------------------------------------------


def test_fusion_adds_one_over_constant_plus_rank_for_each_list() -> None:
    fused = dict(reciprocal_rank_fusion([[10, 20], [20, 30]], constant=60))
    assert fused[10] == pytest.approx(1 / 61)
    assert fused[20] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[30] == pytest.approx(1 / 62)


def test_the_constant_defaults_to_60() -> None:
    assert dict(reciprocal_rank_fusion([[7]]))[7] == pytest.approx(1 / 61)


def test_a_chunk_ranked_well_by_both_lists_beats_one_ranked_well_by_only_one() -> None:
    # 1 is first in the first list only. 2 is second in the first list and first in the second.
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 9]])
    assert [chunk_id for chunk_id, _ in fused][:2] == [2, 1]


def test_a_chunk_low_in_both_lists_can_still_beat_the_top_of_one() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3, 4, 5], [6, 7, 8, 9, 5]])
    assert fused[0][0] == 5  # fifth in both: 2/65 is more than 1/61


def test_equal_scores_are_ordered_by_chunk_id_whatever_the_list_order() -> None:
    for lists in ([[5], [3]], [[3], [5]], [[9, 5], [4, 3]]):
        fused = reciprocal_rank_fusion(lists)
        scores = [score for _, score in fused]
        tied = [cid for cid, score in fused if score == scores[0]]
        assert tied == sorted(tied)
    assert [cid for cid, _ in reciprocal_rank_fusion([[5], [3]])] == [3, 5]


def test_a_chunk_in_two_lists_at_swapped_ranks_ties_exactly() -> None:
    fused = reciprocal_rank_fusion([[8, 2], [2, 8]])
    assert fused[0][1] == fused[1][1]
    assert [cid for cid, _ in fused] == [2, 8]


def test_fusing_nothing_gives_nothing() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# --- the keyword list ------------------------------------------------------------------------

REVENUE = "Net revenue for fiscal 2022 was 5.2 billion dollars, up 8 percent from the prior year."
DIVIDEND = "The board declared a quarterly dividend of 0.25 per share."
RISKS = "Risk factors include supply chain disruption and changes in interest rates."


def fill_filings(session: Session, **kwargs) -> None:
    store_chunks(
        session,
        chunks=[(unit(1), [3], REVENUE), (unit(2), [4], DIVIDEND), (unit(3), [5], RISKS)],
        **kwargs,
    )


def test_the_keyword_list_is_not_empty_on_a_real_looking_question(session: Session) -> None:
    fill_filings(session)
    # "dividend" and "history" are not in the revenue chunk, so a query that required every word
    # (the default AND) would find nothing in it. The words are joined with OR instead.
    question = "What was the company's net revenue and dividend history in fiscal 2022?"
    hits = keyword_search(
        session, workspace_id="w1", question=question, query_embedding=QUERY, embedding_model=MODEL
    )
    found = {h.text for h in hits}
    assert REVENUE in found and DIVIDEND in found
    assert RISKS not in found  # shares no word with the question
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_the_chunk_with_more_of_the_question_words_ranks_first(session: Session) -> None:
    fill_filings(session)
    question = "net revenue fiscal 2022 dividend"
    hits = keyword_search(
        session, workspace_id="w1", question=question, query_embedding=QUERY, embedding_model=MODEL
    )
    assert [h.text for h in hits][:2] == [REVENUE, DIVIDEND]


def test_stop_words_and_word_forms_are_handled_by_the_english_configuration(
    session: Session,
) -> None:
    fill_filings(session)
    hits = keyword_search(
        session,
        workspace_id="w1",
        question="Which dividends were declared by the boards?",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert [h.text for h in hits] == [DIVIDEND]  # "dividends" and "boards" are stemmed


def test_a_question_of_only_stop_words_matches_nothing(session: Session) -> None:
    fill_filings(session)
    hits = keyword_search(
        session,
        workspace_id="w1",
        question="what is the of and",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert hits == []


def test_equal_keyword_scores_are_ordered_by_chunk_id(session: Session) -> None:
    store_chunks(
        session,
        chunks=[(unit(i), [i + 1], "identical sentence about zebras") for i in (4, 2, 3)],
    )
    hits = keyword_search(
        session,
        workspace_id="w1",
        question="zebras",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert ids(hits) == sorted(ids(hits)) and len(hits) == 3


def test_the_keyword_list_is_cut_at_its_size(session: Session) -> None:
    store_chunks(session, chunks=[(unit(i), [1], f"zebra number {i}") for i in range(1, 8)])
    hits = keyword_search(
        session,
        workspace_id="w1",
        question="zebra",
        query_embedding=QUERY,
        embedding_model=MODEL,
        k=3,
    )
    assert len(hits) == 3


# --- the question is a parameter, never part of the SQL -------------------------------------

HOSTILE = "x'); DROP TABLE chunks; -- & | ! ( ) : * <-> \\ \"quoted\" 'single' %s %(name)s"


def statement(question: str):
    return keyword_statement(
        workspace_id="w1",
        question=question,
        query_embedding=QUERY,
        embedding_model=MODEL,
        limit=30,
    )


def test_the_question_is_a_bound_parameter_not_part_of_the_sql_text() -> None:
    question = "What was net revenue in fiscal 2022?"
    compiled = statement(question).compile(dialect=postgresql.dialect())
    assert question not in str(compiled)
    assert "revenue" not in str(compiled)
    assert question in compiled.params.values()


def test_a_hostile_question_is_not_in_the_sql_text_either() -> None:
    compiled = statement(HOSTILE).compile(dialect=postgresql.dialect())
    assert "DROP TABLE" not in str(compiled)
    assert HOSTILE in compiled.params.values()


def test_the_or_query_is_built_in_the_database_from_the_parameter() -> None:
    sql = str(statement("net revenue").compile(dialect=postgresql.dialect()))
    assert "plainto_tsquery" in sql  # parsed by Postgres, not by Python string handling
    assert "english" in sql


def test_a_hostile_question_runs_and_changes_nothing(session: Session) -> None:
    fill_filings(session)
    hits = keyword_search(
        session,
        workspace_id="w1",
        question=HOSTILE,
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert isinstance(hits, list)
    assert session.scalar(select(func.count()).select_from(Chunk)) == 3  # nothing dropped
    assert session.scalar(text("SELECT to_regclass('chunks') IS NOT NULL"))


@pytest.mark.parametrize("question", ["", "   ", "\n"], ids=["empty", "spaces", "newline"])
def test_an_empty_question_is_refused(session: Session, question: str) -> None:
    with pytest.raises(ValueError):
        keyword_search(
            session,
            workspace_id="w1",
            question=question,
            query_embedding=QUERY,
            embedding_model=MODEL,
        )
    with pytest.raises(ValueError):
        hybrid_search(
            session,
            workspace_id="w1",
            question=question,
            query_embedding=QUERY,
            embedding_model=MODEL,
        )


# --- workspace and model filters apply to both lists ----------------------------------------

SHARED = "the quarterly report mentions zebras and giraffes"


def fill_other_places(session: Session) -> None:
    """The same sentence, with the same vector as the question, in places that must not be seen."""
    store_chunks(session, workspace="w1", model=MODEL, chunks=[(blend(0, 1, 0.9), [1], SHARED)])
    store_chunks(session, workspace="w2", model=MODEL, chunks=[(unit(0), [1], SHARED)])
    store_chunks(session, workspace="w1", model="model-b", chunks=[(unit(0), [1], SHARED)])


def test_the_keyword_list_only_sees_this_workspace_and_model(session: Session) -> None:
    fill_other_places(session)
    mine = chunk_ids(session, "w1", MODEL)[SHARED]
    hits = keyword_search(
        session,
        workspace_id="w1",
        question="zebras",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert ids(hits) == [mine]


def test_the_vector_list_inside_hybrid_search_only_sees_this_workspace_and_model(
    session: Session,
) -> None:
    fill_other_places(session)
    mine = chunk_ids(session, "w1", MODEL)[SHARED]
    # No word of the question appears in any chunk, so only the vector list can return chunks.
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="xylophone",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert ids(hits) == [mine]


def test_hybrid_search_with_both_lists_only_sees_this_workspace_and_model(
    session: Session,
) -> None:
    fill_other_places(session)
    mine = chunk_ids(session, "w1", MODEL)[SHARED]
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="zebras",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert ids(hits) == [mine]
    other = hybrid_search(
        session,
        workspace_id="w2",
        question="zebras",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert ids(other) == [chunk_ids(session, "w2", MODEL)[SHARED]]
    assert (
        hybrid_search(
            session,
            workspace_id="w3",
            question="zebras",
            query_embedding=QUERY,
            embedding_model=MODEL,
        )
        == []
    )


def test_a_workspace_and_a_model_are_required() -> None:
    for kwargs in ({"workspace_id": ""}, {"embedding_model": ""}):
        args = {
            "workspace_id": "w1",
            "question": "zebras",
            "query_embedding": QUERY,
            "embedding_model": MODEL,
            **kwargs,
        }
        with pytest.raises(ValueError):
            hybrid_search(None, **args)  # type: ignore[arg-type]  # refused before any query
        with pytest.raises(ValueError):
            keyword_search(None, **args)  # type: ignore[arg-type]


# --- merging ----------------------------------------------------------------------------------


def test_a_chunk_found_by_both_lists_beats_one_found_by_only_the_vector_list(
    session: Session,
) -> None:
    store_chunks(
        session,
        chunks=[
            (unit(0), [1], "nothing relevant here"),  # vector rank 1, no keyword match
            (blend(0, 1, 0.9), [2], "kangaroo migration patterns"),  # vector rank 2, keyword 1
            (blend(0, 2, 0.5), [3], "unrelated filler text"),  # vector rank 3
        ],
    )
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="kangaroo migration",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert [h.text for h in hits] == [
        "kangaroo migration patterns",  # 1/62 + 1/61
        "nothing relevant here",  # 1/61
        "unrelated filler text",  # 1/63
    ]
    assert [h.rank for h in hits] == [1, 2, 3]


def test_a_chunk_far_in_vector_space_is_rescued_by_a_keyword_match(session: Session) -> None:
    fillers = [(blend(0, i, 0.99 - 0.001 * i), [i], f"filler {i}") for i in range(1, 9)]
    store_chunks(session, chunks=[*fillers, (unit(20), [30], "the zxqvword appears here")])
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="zxqvword",
        query_embedding=QUERY,
        embedding_model=MODEL,
        vector_list_size=5,
    )
    assert len(hits) == 5
    assert "the zxqvword appears here" in {h.text for h in hits}


@pytest.mark.parametrize("keyword_chunk_first", [True, False])
def test_equal_fused_scores_are_ordered_by_chunk_id(
    session: Session, keyword_chunk_first: bool
) -> None:
    near = (unit(0), [1], "closest to the question, no shared word")  # vector rank 1 only
    keyword = (
        unit(9),
        [2],
        "contains the zxqvword",
    )  # keyword rank 1 only: outside the vector list
    store_chunks(session, chunks=[keyword, near] if keyword_chunk_first else [near, keyword])
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="zxqvword",
        query_embedding=QUERY,
        embedding_model=MODEL,
        vector_list_size=1,
    )
    assert len(hits) == 2
    assert ids(hits) == sorted(ids(hits))  # each scored 1/61: the lower id comes first
    assert hits[0].text == (keyword[2] if keyword_chunk_first else near[2])


def test_the_final_list_has_five_hits_ranked_one_to_five(session: Session) -> None:
    store_chunks(
        session, chunks=[(blend(0, i, 0.99 - 0.01 * i), [i], f"zebra {i}") for i in range(1, 11)]
    )
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="zebra",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert len({h.chunk_id for h in hits}) == 5


def test_a_chunk_found_by_both_lists_appears_once_with_its_text_and_vector_distance(
    session: Session,
) -> None:
    store_chunks(session, chunks=[(blend(0, 1, 0.6), [4, 5], "zebra crossing")])
    (hit,) = hybrid_search(
        session,
        workspace_id="w1",
        question="zebra",
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert (hit.text, hit.pages, hit.document) == ("zebra crossing", (4, 5), "doc")
    assert hit.distance == pytest.approx(0.4)  # cosine distance 1 - 0.6, as in vector search


def test_a_chunk_found_only_by_keyword_carries_its_vector_distance_too(session: Session) -> None:
    store_chunks(session, chunks=[(unit(0), [1], "near, no match"), (unit(1), [2], "zxqvword")])
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="zxqvword",
        query_embedding=QUERY,
        embedding_model=MODEL,
        vector_list_size=1,
    )
    by_text = {h.text: h for h in hits}
    assert by_text["zxqvword"].distance == pytest.approx(1.0)  # orthogonal to the question


# --- the vector-only path is unchanged -------------------------------------------------------


def test_with_no_keyword_match_hybrid_search_gives_exactly_the_vector_search_result(
    session: Session,
) -> None:
    store_chunks(
        session,
        chunks=[(blend(0, i, 0.95 - 0.05 * i), [i], f"passage number {i}") for i in range(1, 9)],
    )
    wanted = search(session, workspace_id="w1", query_embedding=QUERY, embedding_model=MODEL, k=5)
    hits = hybrid_search(
        session,
        workspace_id="w1",
        question="xylophone",  # appears in no chunk
        query_embedding=QUERY,
        embedding_model=MODEL,
    )
    assert hits == wanted


def test_vector_search_still_returns_closest_first_with_the_same_fields(session: Session) -> None:
    store_chunks(session, chunks=[(blend(0, 1, 0.6), [2], "far"), (unit(0), [1], "near")])
    hits = search(session, workspace_id="w1", query_embedding=QUERY, embedding_model=MODEL, k=5)
    assert [(h.text, h.rank) for h in hits] == [("near", 1), ("far", 2)]
    assert hits[0].distance == pytest.approx(0.0)
