import uuid

import psycopg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DataError, IntegrityError, ProgrammingError
from sqlalchemy.orm import Session

import src.common.db as db_module
from eval.experiments.hybrid import keyword_search
from src.common.config import MissingSettingError, Settings
from src.common.db import (
    SCOPED_ROLE,
    WEB_ROLE,
    database_url,
    make_engine,
    scope_to_workspace,
    set_role_password,
    web_password,
)
from src.common.models import (
    EMBEDDING_DIMENSIONS,
    SOURCE_FORMAT_RULE,
    SOURCE_FORMATS,
    Base,
    Chunk,
    Document,
    EmbeddingCacheEntry,
)
from tests.conftest import REPO_ROOT, alembic_config, temporary_database
from tests.test_retrieval_vector import MODEL, unit
from tests.test_retrieval_vector import store as store_chunks

VECTOR = [0.0] * EMBEDDING_DIMENSIONS


def add_document(session: Session, workspace: str = "w1", name: str = "doc") -> Document:
    document = Document(
        workspace_id=workspace, name=name, file_sha256="abc", page_count=3, parser="pypdf test"
    )
    session.add(document)
    session.flush()
    return document


def make_chunk(document: Document, **overrides) -> Chunk:
    values = {
        "workspace_id": document.workspace_id,
        "document_id": document.id,
        "chunk_index": 0,
        "text": "some text",
        "token_count": 2,
        "pages": [1],
        "embedding": VECTOR,
        "embedding_model": "model-a",
    }
    values.update(overrides)
    return Chunk(**values)


# --- the migration ------------------------------------------------------------------------


def test_the_migration_creates_both_tables_with_a_1536_number_vector(engine) -> None:
    assert {"documents", "chunks"} <= set(inspect(engine).get_table_names())
    with engine.connect() as conn:
        column_type = conn.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()
    assert column_type == "vector(1536)"


def test_the_models_and_the_migration_describe_the_same_tables(engine) -> None:
    with engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"compare_type": False})
        assert compare_metadata(context, Base.metadata) == []


def test_every_chunk_row_has_a_workspace_and_a_model_column(engine) -> None:
    chunk_columns = {c["name"]: c for c in inspect(engine).get_columns("chunks")}
    document_columns = {c["name"]: c for c in inspect(engine).get_columns("documents")}
    assert not chunk_columns["workspace_id"]["nullable"]
    assert not chunk_columns["embedding_model"]["nullable"]
    assert not document_columns["workspace_id"]["nullable"]


def test_downgrade_removes_the_tables_and_upgrade_brings_them_back() -> None:
    with temporary_database() as url:
        config = alembic_config(url)
        engine = make_engine(url)
        try:
            command.downgrade(config, "base")
            assert not {"documents", "chunks"} & set(inspect(engine).get_table_names())
            command.upgrade(config, "head")
            assert {"documents", "chunks"} <= set(inspect(engine).get_table_names())
        finally:
            engine.dispose()


def test_a_database_can_be_migrated_twice_safely() -> None:
    with temporary_database() as url:
        command.upgrade(alembic_config(url), "head")  # already at head: does nothing


# --- the rules the tables enforce ---------------------------------------------------------


def test_a_document_and_chunk_can_be_stored_and_read_back(session: Session) -> None:
    document = add_document(session)
    session.add(make_chunk(document, pages=[2, 3], text="hello"))
    session.commit()
    stored = session.query(Chunk).one()
    assert stored.pages == [2, 3] and stored.text == "hello"
    assert stored.embedding_model == "model-a" and len(stored.embedding) == EMBEDDING_DIMENSIONS
    assert stored.created_at is not None


def test_a_document_needs_a_workspace(session: Session) -> None:
    with pytest.raises(IntegrityError):
        add_document(session, workspace="")


def test_a_chunk_needs_a_workspace(session: Session) -> None:
    document = add_document(session)
    session.add(make_chunk(document, workspace_id=""))
    with pytest.raises(IntegrityError):
        session.flush()


def test_a_chunk_needs_an_embedding_model_name(session: Session) -> None:
    document = add_document(session)
    session.add(make_chunk(document, embedding_model=""))
    with pytest.raises(IntegrityError):
        session.flush()


def test_a_chunk_needs_at_least_one_page(session: Session) -> None:
    document = add_document(session)
    session.add(make_chunk(document, pages=[]))
    with pytest.raises(IntegrityError):
        session.flush()


def test_a_chunk_cannot_claim_a_different_workspace_than_its_document(session: Session) -> None:
    document = add_document(session, workspace="w1")
    session.add(make_chunk(document, workspace_id="w2"))
    with pytest.raises(IntegrityError):
        session.flush()


def test_two_documents_cannot_share_a_name_in_one_workspace(session: Session) -> None:
    add_document(session, "w1", "same")
    with pytest.raises(IntegrityError):
        add_document(session, "w1", "same")


def test_the_same_document_name_is_fine_in_another_workspace(session: Session) -> None:
    add_document(session, "w1", "same")
    add_document(session, "w2", "same")
    session.commit()
    assert session.query(Document).count() == 2


def test_a_chunk_index_cannot_repeat_for_the_same_document_and_model(session: Session) -> None:
    document = add_document(session)
    session.add(make_chunk(document))
    session.flush()
    session.add(make_chunk(document))
    with pytest.raises(IntegrityError):
        session.flush()


def test_the_same_chunk_can_be_stored_for_two_embedding_models(session: Session) -> None:
    document = add_document(session)
    session.add_all([make_chunk(document), make_chunk(document, embedding_model="model-b")])
    session.commit()
    assert session.query(Chunk).count() == 2


def test_deleting_a_document_deletes_its_chunks(session: Session) -> None:
    keep = add_document(session, "w1", "keep")
    gone = add_document(session, "w1", "gone")
    session.add_all([make_chunk(keep), make_chunk(gone), make_chunk(gone, chunk_index=1)])
    session.commit()

    session.delete(gone)
    session.commit()
    assert session.query(Chunk).count() == 1
    assert session.query(Chunk).one().document_id == keep.id


def test_postgres_refuses_text_containing_a_nul_character(session: Session) -> None:
    """The cause of the five failed filings: PDF text can contain NUL, a text column cannot."""
    document = add_document(session)
    session.add(make_chunk(document, text="a word, then a NUL \x00 character"))
    with pytest.raises(DataError):
        session.flush()


# --- migration 0002: text counts on documents, nothing else changes -------------------------

NEW_COLUMNS = {"characters_parsed", "characters_removed", "pages_without_text"}
# ctid is where Postgres keeps a row on disk: it changes if the row is rewritten.
DOCUMENT_ROWS = (
    "SELECT ctid::text, id, workspace_id, name, file_sha256, page_count, parser, created_at "
    "FROM documents ORDER BY id"
)
CHUNK_ROWS = (
    "SELECT ctid::text, id, workspace_id, document_id, chunk_index, text, token_count, pages, "
    "embedding::text, embedding_model, created_at FROM chunks ORDER BY id"
)


def test_migration_0002_leaves_every_existing_row_and_vector_untouched_both_ways() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0001")
        engine = make_engine(url)
        try:
            vector = "[" + ",".join(f"{i / EMBEDDING_DIMENSIONS:.6f}" for i in range(1536)) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser) VALUES ('w1', 'doc', 'abc', 3, 'pypdf 7.2.0')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model) VALUES "
                        "('w1', 1, 0, 'some text', 2, '{1,2}', :v, 'model-a'), "
                        "('w1', 1, 1, 'more text', 2, '{3}', :v, 'model-a')"
                    ),
                    {"v": vector},
                )

            def snapshot():
                with engine.connect() as conn:
                    documents = [tuple(r) for r in conn.execute(text(DOCUMENT_ROWS))]
                    chunks = [tuple(r) for r in conn.execute(text(CHUNK_ROWS))]
                return documents, chunks

            before = snapshot()
            assert len(before[0]) == 1 and len(before[1]) == 2

            command.upgrade(config, "0002")
            assert snapshot() == before
            with engine.connect() as conn:
                added = conn.execute(
                    text(
                        "SELECT characters_parsed, characters_removed, pages_without_text "
                        "FROM documents"
                    )
                ).one()
            assert tuple(added) == (None, None, None)  # existing documents: not measured

            command.downgrade(config, "0001")
            assert snapshot() == before
            columns = {c["name"] for c in inspect(engine).get_columns("documents")}
            assert not NEW_COLUMNS & columns

            command.upgrade(config, "0002")  # and forward again
            assert snapshot() == before
        finally:
            engine.dispose()


def test_migration_0002_does_not_touch_the_chunks_table_definition() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        engine = make_engine(url)
        try:
            command.upgrade(config, "0001")
            chunks_before = inspect(engine).get_columns("chunks")
            command.upgrade(config, "0002")
            assert repr(inspect(engine).get_columns("chunks")) == repr(chunks_before)
            assert NEW_COLUMNS <= {c["name"] for c in inspect(engine).get_columns("documents")}
        finally:
            engine.dispose()


def test_removed_characters_cannot_exceed_parsed_ones(session: Session) -> None:
    session.add(
        Document(
            workspace_id="w1",
            name="d",
            file_sha256="abc",
            page_count=3,
            parser="p",
            characters_parsed=10,
            characters_removed=11,
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_pages_without_text_cannot_exceed_the_page_count(session: Session) -> None:
    session.add(
        Document(
            workspace_id="w1",
            name="d",
            file_sha256="abc",
            page_count=3,
            parser="p",
            pages_without_text=4,
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_counts_within_the_rules_are_stored(session: Session) -> None:
    session.add(
        Document(
            workspace_id="w1",
            name="d",
            file_sha256="abc",
            page_count=3,
            parser="p",
            characters_parsed=10,
            characters_removed=10,
            pages_without_text=3,
        )
    )
    session.commit()
    stored = session.query(Document).one()
    assert (stored.characters_parsed, stored.characters_removed, stored.pages_without_text) == (
        10,
        10,
        3,
    )


# --- migration 0003: the embedding cache, a new table and nothing else ----------------------

HASH_A = "a" * 64
HASH_B = "b" * 64


@pytest.fixture
def cache_session(session: Session) -> Session:
    session.execute(text("TRUNCATE embedding_cache"))
    session.commit()
    return session


def cache_entry(**overrides) -> EmbeddingCacheEntry:
    values = {
        "workspace_id": "w1",
        "embedding_model": "model-a",
        "text_sha256": HASH_A,
        "embedding": VECTOR,
        "token_count": 5,
    }
    values.update(overrides)
    return EmbeddingCacheEntry(**values)


def test_migration_0003_adds_only_the_cache_table_and_leaves_every_row_untouched() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0002")
        engine = make_engine(url)
        try:
            vector = "[" + ",".join(f"{i / EMBEDDING_DIMENSIONS:.6f}" for i in range(1536)) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser) VALUES ('w1', 'doc', 'abc', 3, 'pypdf 7.2.0')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model) VALUES "
                        "('w1', 1, 0, 'some text', 2, '{1,2}', :v, 'model-a')"
                    ),
                    {"v": vector},
                )

            def snapshot():
                with engine.connect() as conn:
                    documents = [tuple(r) for r in conn.execute(text(DOCUMENT_ROWS))]
                    chunks = [tuple(r) for r in conn.execute(text(CHUNK_ROWS))]
                return documents, chunks

            before = snapshot()
            tables_before = set(inspect(engine).get_table_names())
            columns_before = {
                t: repr(inspect(engine).get_columns(t)) for t in ("documents", "chunks")
            }
            assert "embedding_cache" not in tables_before

            command.upgrade(config, "0003")
            assert snapshot() == before
            assert set(inspect(engine).get_table_names()) == tables_before | {"embedding_cache"}
            for table, columns in columns_before.items():
                assert repr(inspect(engine).get_columns(table)) == columns

            command.downgrade(config, "0002")
            assert snapshot() == before
            assert set(inspect(engine).get_table_names()) == tables_before

            command.upgrade(config, "0003")  # and forward again
            assert snapshot() == before
        finally:
            engine.dispose()


def test_the_cache_table_has_a_1536_number_vector_and_no_nullable_columns(engine) -> None:
    columns = {c["name"]: c for c in inspect(engine).get_columns("embedding_cache")}
    assert set(columns) == {
        "workspace_id",
        "embedding_model",
        "text_sha256",
        "embedding",
        "token_count",
        "created_at",
    }
    assert not any(c["nullable"] for c in columns.values())
    with engine.connect() as conn:
        column_type = conn.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'embedding_cache'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()
    assert column_type == "vector(1536)"


def test_the_cache_stores_no_document_text(engine) -> None:
    names = {c["name"] for c in inspect(engine).get_columns("embedding_cache")}
    assert not {"text", "content", "chunk_text"} & names


def test_the_same_key_cannot_be_stored_twice(cache_session: Session) -> None:
    cache_session.add(cache_entry())
    cache_session.flush()
    cache_session.add(cache_entry())
    with pytest.raises(IntegrityError):
        cache_session.flush()


def test_the_same_text_hash_is_fine_for_another_model_or_workspace(
    cache_session: Session,
) -> None:
    cache_session.add_all(
        [
            cache_entry(),
            cache_entry(embedding_model="model-b"),
            cache_entry(workspace_id="w2"),
            cache_entry(text_sha256=HASH_B),
        ]
    )
    cache_session.commit()
    assert cache_session.query(EmbeddingCacheEntry).count() == 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"workspace_id": ""},
        {"embedding_model": ""},
        {"text_sha256": "abc"},  # not a SHA-256
        {"text_sha256": "A" * 64},  # upper case: we always store lower case
        {"token_count": -1},
    ],
)
def test_the_cache_refuses_bad_rows(cache_session: Session, overrides: dict) -> None:
    cache_session.add(cache_entry(**overrides))
    with pytest.raises(IntegrityError):
        cache_session.flush()


def test_cached_vectors_outlive_the_document_they_were_made_for(cache_session: Session) -> None:
    document = add_document(cache_session)
    cache_session.add(cache_entry())
    cache_session.commit()
    cache_session.delete(document)
    cache_session.commit()
    assert cache_session.query(EmbeddingCacheEntry).count() == 1


# --- migration 0004: file format and section path, two columns and nothing else -------------


def test_migration_0004_leaves_every_existing_row_untouched_and_is_fully_reversible() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0003")
        engine = make_engine(url)
        try:
            vector = "[" + ",".join(f"{i / EMBEDDING_DIMENSIONS:.6f}" for i in range(1536)) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser) VALUES ('w1', 'doc', 'abc', 3, 'pypdf 7.2.0')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model) VALUES "
                        "('w1', 1, 0, 'some text', 2, '{1,2}', :v, 'model-a')"
                    ),
                    {"v": vector},
                )
                conn.execute(
                    text(
                        "INSERT INTO embedding_cache (workspace_id, embedding_model, text_sha256, "
                        "embedding, token_count) VALUES ('w1', 'model-a', :h, :v, 2)"
                    ),
                    {"h": "a" * 64, "v": vector},
                )

            def snapshot():
                with engine.connect() as conn:
                    documents = [tuple(r) for r in conn.execute(text(DOCUMENT_ROWS))]
                    chunks = [tuple(r) for r in conn.execute(text(CHUNK_ROWS))]
                    cache = [
                        tuple(r)
                        for r in conn.execute(
                            text("SELECT ctid::text, * FROM embedding_cache ORDER BY text_sha256")
                        )
                    ]
                return documents, chunks, cache

            def columns(table: str) -> set[str]:
                return {c["name"] for c in inspect(engine).get_columns(table)}

            before = snapshot()
            documents_before, chunks_before = columns("documents"), columns("chunks")
            tables_before = set(inspect(engine).get_table_names())

            command.upgrade(config, "0004")
            assert snapshot() == before  # no row was rewritten or changed
            assert columns("documents") == documents_before | {"source_format"}
            assert columns("chunks") == chunks_before | {"section"}
            assert set(inspect(engine).get_table_names()) == tables_before
            with engine.connect() as conn:
                added = (
                    conn.execute(text("SELECT source_format FROM documents")).scalar_one(),
                    conn.execute(text("SELECT section FROM chunks")).scalar_one(),
                )
            assert added == ("pdf", None)  # existing documents are PDFs, chunks have no section

            command.downgrade(config, "0003")
            assert snapshot() == before
            assert columns("documents") == documents_before
            assert columns("chunks") == chunks_before
            constraints = {c["name"] for c in inspect(engine).get_check_constraints("documents")}
            assert "ck_documents_source_format" not in constraints

            command.upgrade(config, "0004")  # and forward again
            assert snapshot() == before
        finally:
            engine.dispose()


def test_migration_0004_downgrade_drops_the_section_paths_of_other_formats_and_nothing_else() -> (
    None
):
    with temporary_database() as url:
        config = alembic_config(url)
        engine = make_engine(url)
        try:
            vector = "[" + ",".join("0" for _ in range(1536)) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser, source_format) VALUES ('w1', 'notes', 'abc', 1, 'docx', 'docx')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model, section) VALUES "
                        "('w1', 1, 0, 'body', 1, '{1}', :v, 'model-a', '{Report,Results}')"
                    ),
                    {"v": vector},
                )
            command.downgrade(config, "0003")
            with engine.connect() as conn:
                row = conn.execute(text("SELECT text, pages, embedding_model FROM chunks")).one()
            assert tuple(row) == ("body", [1], "model-a")  # the chunk itself is intact
        finally:
            engine.dispose()


def test_a_document_is_a_pdf_unless_it_says_otherwise(session: Session) -> None:
    document = add_document(session)
    session.commit()
    assert session.query(Document.source_format).filter_by(id=document.id).scalar() == "pdf"


@pytest.mark.parametrize("source_format", SOURCE_FORMATS)
def test_every_listed_format_can_be_stored(session: Session, source_format: str) -> None:
    session.add(
        Document(
            workspace_id="w1",
            name="d",
            file_sha256="abc",
            page_count=1,
            parser="p",
            source_format=source_format,
        )
    )
    session.commit()
    assert session.query(Document.source_format).scalar() == source_format


@pytest.mark.parametrize("source_format", ["rtf", "", "PDF", "pdf "])
def test_an_unknown_format_is_refused(session: Session, source_format: str) -> None:
    session.add(
        Document(
            workspace_id="w1",
            name="d",
            file_sha256="abc",
            page_count=1,
            parser="p",
            source_format=source_format,
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_a_document_must_have_a_format(session: Session) -> None:
    session.execute(text("SELECT 1"))
    with pytest.raises(IntegrityError):
        session.execute(
            text(
                "INSERT INTO documents (workspace_id, name, file_sha256, page_count, parser, "
                "source_format) VALUES ('w1', 'd', 'abc', 1, 'p', NULL)"
            )
        )


def test_the_format_list_in_the_models_matches_the_migration() -> None:
    assert SOURCE_FORMATS == ("pdf", "markdown", "text", "html", "docx", "csv")
    rule = SOURCE_FORMAT_RULE
    assert rule == "source_format IN ('pdf', 'markdown', 'text', 'html', 'docx', 'csv')"


def test_a_chunk_section_is_stored_in_order_and_may_be_empty_or_missing(session: Session) -> None:
    document = add_document(session)
    session.add_all(
        [
            make_chunk(document, chunk_index=0, section=["Annual report", "Résultats 日本語"]),
            make_chunk(document, chunk_index=1, section=[]),
            make_chunk(document, chunk_index=2),  # no section given: NULL
        ]
    )
    session.commit()
    rows = session.query(Chunk.chunk_index, Chunk.section).order_by(Chunk.chunk_index).all()
    assert [tuple(r) for r in rows] == [
        (0, ["Annual report", "Résultats 日本語"]),
        (1, []),
        (2, None),
    ]


# --- migration 0005: a full-text index on the chunk text, an expression index and nothing else --

TEXT_INDEX = "ix_chunks_text_fts"


def chunk_index_names(engine) -> set[str]:
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"))
        return {r[0] for r in rows}


def test_migration_0005_adds_only_an_index_and_is_fully_reversible() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0004")
        engine = make_engine(url)
        try:
            vector = "[" + ",".join(f"{i / EMBEDDING_DIMENSIONS:.6f}" for i in range(1536)) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser) VALUES ('w1', 'doc', 'abc', 3, 'pypdf 7.2.0')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model) VALUES "
                        "('w1', 1, 0, 'net revenue grew', 3, '{1,2}', :v, 'model-a'), "
                        "('w1', 1, 1, 'the dividend was paid', 4, '{3}', :v, 'model-a')"
                    ),
                    {"v": vector},
                )

            def snapshot():
                with (
                    engine.connect() as conn
                ):  # ctid is the row's place on disk: a rewrite moves it
                    return [
                        [tuple(r) for r in conn.execute(text(f"SELECT ctid::text, * FROM {t}"))]
                        for t in ("documents", "chunks", "embedding_cache")
                    ]

            def columns(table: str) -> set[str]:
                return {c["name"] for c in inspect(engine).get_columns(table)}

            before = snapshot()
            indexes_before = chunk_index_names(engine)
            chunk_columns, tables = columns("chunks"), set(inspect(engine).get_table_names())
            assert TEXT_INDEX not in indexes_before

            command.upgrade(config, "0005")
            assert snapshot() == before  # no row was rewritten or changed
            assert chunk_index_names(engine) == indexes_before | {TEXT_INDEX}
            assert columns("chunks") == chunk_columns  # an expression index: no new column
            assert set(inspect(engine).get_table_names()) == tables
            with engine.connect() as conn:
                definition = conn.execute(
                    text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"), {"n": TEXT_INDEX}
                ).scalar_one()
            assert "USING gin" in definition
            assert "to_tsvector('english'::regconfig, text)" in definition

            command.downgrade(config, "0004")
            assert snapshot() == before
            assert chunk_index_names(engine) == indexes_before  # only that index was dropped
            assert columns("chunks") == chunk_columns

            command.upgrade(config, "0005")  # and forward again
            assert snapshot() == before
            assert chunk_index_names(engine) == indexes_before | {TEXT_INDEX}
        finally:
            engine.dispose()


def test_the_keyword_search_loses_the_text_index_under_row_level_security(
    engine, session: Session
) -> None:
    # Three chunks match the question and 400 do not, so the index is worth using.
    store_chunks(
        session,
        chunks=[(unit(i), [i], f"passage {i} about revenue and dividends") for i in range(1, 4)],
    )
    session.execute(
        text(
            "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, token_count, "
            "pages, embedding, embedding_model) "
            "SELECT 'w1', d.id, 100 + g, 'filler passage ' || g || ' about shipping and weather', "
            "5, ARRAY[1], CAST(:v AS vector), 'model-a' "
            "FROM documents d, generate_series(1, 400) AS g WHERE d.name = 'doc'"
        ),
        {"v": "[" + ",".join(["0.01"] * EMBEDDING_DIMENSIONS) + "]"},
    )
    session.commit()
    session.execute(text("ANALYZE chunks"))
    session.execute(text("SET LOCAL enable_seqscan = off"))  # a table this small may be scanned
    sent: list[tuple[str, object]] = []

    def capture(conn, cursor, statement, parameters, context, executemany) -> None:
        sent.append((statement, parameters))

    event.listen(engine, "before_cursor_execute", capture)
    try:
        hits = keyword_search(
            session,
            workspace_id="w1",
            question="net revenue and dividends",
            query_embedding=unit(0),
            embedding_model=MODEL,
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert len(hits) == 3  # the 400 filler chunks share no word with the question
    statement, parameters = sent[-1]

    def plan() -> str:
        rows = session.connection().exec_driver_sql("EXPLAIN " + statement, parameters)
        return "\n".join(row[0] for row in rows)

    # Under the workspace scope (still active: same transaction, as rag_app) the policy acts as a
    # barrier: Postgres applies only leakproof operators before it, and @@ (ts_match_vq) is not
    # leakproof. So the planner cannot use the GIN index and filters the workspace's rows one by
    # one. This is the measured cost of row-level security for keyword search; nothing is marked
    # leakproof to get the index back.
    scoped = plan()
    assert TEXT_INDEX not in scoped
    assert any("Filter" in line and "@@" in line for line in scoped.splitlines())
    # As the owner, outside the policy, the same statement still uses the index: the query's
    # expression is still the one the index was built on.
    session.execute(text("RESET ROLE"))
    assert TEXT_INDEX in plan()


# --- row-level security per workspace (0006) ------------------------------------------------------

SECURED_TABLES = ("documents", "chunks", "embedding_cache")


def row_security(engine) -> dict[str, tuple[bool, bool]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE relname IN ('documents', 'chunks', 'embedding_cache')"
            )
        )
        return {r[0]: (r[1], r[2]) for r in rows}


def policies(engine) -> dict[str, tuple[str, str, str]]:
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT tablename, cmd, qual, with_check FROM pg_policies"))
        return {r[0]: (r[1], r[2], r[3]) for r in rows}


def test_migration_0006_secures_the_three_tables_and_leaves_every_row_untouched() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0005")
        engine = make_engine(url)
        try:
            vector = "[" + ",".join(["0.01"] * EMBEDDING_DIMENSIONS) + "]"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO documents (workspace_id, name, file_sha256, page_count, "
                        "parser) VALUES ('w1', 'doc', 'abc', 3, 'pypdf 7.2.0')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO chunks (workspace_id, document_id, chunk_index, text, "
                        "token_count, pages, embedding, embedding_model) VALUES "
                        "('w1', 1, 0, 'net revenue grew', 3, '{1}', :v, 'model-a')"
                    ),
                    {"v": vector},
                )
                conn.execute(
                    text(
                        "INSERT INTO embedding_cache (workspace_id, embedding_model, text_sha256, "
                        "embedding, token_count) VALUES ('w1', 'model-a', :h, :v, 3)"
                    ),
                    {"h": "a" * 64, "v": vector},
                )

            def snapshot():
                with engine.connect() as conn:  # ctid is the row's place on disk
                    return [
                        [tuple(r) for r in conn.execute(text(f"SELECT ctid::text, * FROM {t}"))]
                        for t in SECURED_TABLES
                    ]

            before = snapshot()
            assert row_security(engine) == {t: (False, False) for t in SECURED_TABLES}

            command.upgrade(config, "0006")
            assert snapshot() == before  # no row was rewritten or changed
            assert row_security(engine) == {t: (True, True) for t in SECURED_TABLES}
            rule = "(workspace_id = current_setting('app.workspace_id'::text, true))"
            assert policies(engine) == {t: ("ALL", rule, rule) for t in SECURED_TABLES}
            with engine.connect() as conn:
                role = conn.execute(
                    text(
                        "SELECT rolcanlogin, rolsuper, rolbypassrls FROM pg_roles "
                        "WHERE rolname = :r"
                    ),
                    {"r": SCOPED_ROLE},
                ).one()
            assert tuple(role) == (False, False, False)

            command.downgrade(config, "0005")
            assert snapshot() == before
            assert row_security(engine) == {t: (False, False) for t in SECURED_TABLES}
            assert policies(engine) == {}
            with engine.connect() as conn:  # the role stays: it belongs to the whole server
                assert (
                    conn.execute(
                        text("SELECT count(*) FROM pg_roles WHERE rolname = :r"), {"r": SCOPED_ROLE}
                    ).scalar_one()
                    == 1
                )

            command.upgrade(config, "0006")  # and forward again
            assert snapshot() == before
            assert row_security(engine) == {t: (True, True) for t in SECURED_TABLES}
        finally:
            engine.dispose()


def two_workspaces(session: Session) -> None:
    for workspace in ("w1", "w2"):
        document = add_document(session, workspace)
        session.add(make_chunk(document))
        session.add(cache_entry(workspace_id=workspace))
    session.commit()


def counts(session: Session, where: str = "") -> tuple[int, ...]:
    return tuple(
        session.execute(text(f"SELECT count(*) FROM {t} {where}")).scalar_one()
        for t in SECURED_TABLES
    )


def test_a_scoped_transaction_sees_only_its_own_workspace(cache_session: Session) -> None:
    two_workspaces(cache_session)
    assert counts(cache_session) == (2, 2, 2)  # the owner, unscoped, sees both
    cache_session.commit()
    scope_to_workspace(cache_session, "w1")
    assert counts(cache_session) == (1, 1, 1)
    assert counts(cache_session, "WHERE workspace_id = 'w2'") == (0, 0, 0)  # asked by name
    cache_session.rollback()


def test_the_role_with_no_workspace_set_sees_no_rows(cache_session: Session) -> None:
    two_workspaces(cache_session)
    cache_session.execute(text(f"SET LOCAL ROLE {SCOPED_ROLE}"))
    assert counts(cache_session) == (0, 0, 0)
    cache_session.rollback()


def test_a_workspace_with_no_rows_sees_none_of_the_others(cache_session: Session) -> None:
    two_workspaces(cache_session)
    scope_to_workspace(cache_session, "w3")
    assert counts(cache_session) == (0, 0, 0)
    cache_session.rollback()


def test_a_scoped_transaction_cannot_write_another_workspace_s_rows(
    cache_session: Session,
) -> None:
    two_workspaces(cache_session)
    scope_to_workspace(cache_session, "w1")
    with pytest.raises(ProgrammingError, match="row-level security"):
        cache_session.execute(
            text(
                "INSERT INTO documents (workspace_id, name, file_sha256, page_count, parser) "
                "VALUES ('w2', 'planted', 'x', 1, 'p')"
            )
        )
    cache_session.rollback()
    scope_to_workspace(cache_session, "w1")
    updated = cache_session.execute(text("UPDATE documents SET parser = 'changed'")).rowcount
    deleted = cache_session.execute(text("DELETE FROM chunks WHERE workspace_id = 'w2'")).rowcount
    assert (updated, deleted) == (1, 0)  # its own document only; w2's chunk is out of reach
    cache_session.rollback()


def test_the_scope_ends_with_the_transaction(cache_session: Session) -> None:
    two_workspaces(cache_session)
    owner = cache_session.execute(text("SELECT current_user")).scalar_one()
    cache_session.commit()
    scope_to_workspace(cache_session, "w1")
    assert cache_session.execute(text("SELECT current_user")).scalar_one() == SCOPED_ROLE
    cache_session.commit()
    assert cache_session.execute(text("SELECT current_user")).scalar_one() == owner
    assert (
        cache_session.execute(
            text("SELECT coalesce(current_setting('app.workspace_id', true), '')")
        ).scalar_one()
        == ""
    )
    assert counts(cache_session) == (2, 2, 2)
    cache_session.rollback()


def test_the_scope_needs_a_workspace(cache_session: Session) -> None:
    with pytest.raises(ValueError, match="workspace_id is required"):
        scope_to_workspace(cache_session, "")


# --- the web app's tables and login (migration 0007) --------------------------------------

WEB_TABLES = ("web_sessions", "ingest_jobs", "web_spend")
NEW_SESSION = (
    "INSERT INTO web_sessions (workspace_id, expires_at) VALUES (:w, now() + interval '1 day')"
)
WEB = "web-" + "1" * 32  # a session's own workspace
OTHER_WEB = "web-" + "2" * 32
SAMPLE = "web-sample"
EVAL = "eval-golden"
REDTEAM = "redteam-a01"


def table_names(engine) -> set[str]:
    return set(inspect(engine).get_table_names())


def test_migration_0007_adds_the_web_tables_and_login_and_leaves_every_row_untouched() -> None:
    with temporary_database(migrate=False) as url:
        config = alembic_config(url)
        command.upgrade(config, "0006")
        engine = make_engine(url)
        try:
            with Session(engine) as s:
                for workspace in (EVAL, WEB):
                    document = add_document(s, workspace)
                    s.add(make_chunk(document))
                    s.add(cache_entry(workspace_id=workspace))
                s.commit()

            def snapshot():
                with engine.connect() as conn:  # ctid is the row's place on disk
                    return [
                        [tuple(r) for r in conn.execute(text(f"SELECT ctid::text, * FROM {t}"))]
                        for t in SECURED_TABLES
                    ]

            def web_policies() -> int:
                with engine.connect() as conn:
                    return conn.execute(
                        text("SELECT count(*) FROM pg_policies WHERE policyname LIKE 'web_%'")
                    ).scalar_one()

            before = snapshot()
            rule = "(workspace_id = current_setting('app.workspace_id'::text, true))"
            command.upgrade(config, "0007")
            assert snapshot() == before  # no row was rewritten or changed
            assert set(WEB_TABLES) <= table_names(engine)
            assert web_policies() == 6  # two restrictive policies on each secured table
            assert row_security(engine) == {t: (True, True) for t in SECURED_TABLES}
            with engine.connect() as conn:
                role = conn.execute(
                    text(
                        "SELECT rolcanlogin, rolsuper, rolbypassrls, rolcreatedb, rolcreaterole, "
                        "rolinherit, rolpassword IS NULL FROM pg_authid WHERE rolname = :r"
                    ),
                    {"r": WEB_ROLE},
                ).one()
                member = conn.execute(
                    text("SELECT pg_has_role(:w, :a, 'MEMBER')"), {"w": WEB_ROLE, "a": SCOPED_ROLE}
                ).scalar_one()
                migration = (REPO_ROOT / "migrations/versions/0007_web_app.py").read_text()
            assert tuple(role)[:6] == (True, False, False, False, False, True)
            assert member is True
            assert "PASSWORD" not in migration.replace("PASSWORD clause", "")

            command.downgrade(config, "0006")
            assert snapshot() == before
            assert not set(WEB_TABLES) & table_names(engine)
            assert web_policies() == 0
            permissive = {t: p for t, p in policies(engine).items()}
            assert permissive == {t: ("ALL", rule, rule) for t in SECURED_TABLES}
            with engine.connect() as conn:  # the role stays: it belongs to the whole server
                assert (
                    conn.execute(
                        text("SELECT count(*) FROM pg_roles WHERE rolname = :r"), {"r": WEB_ROLE}
                    ).scalar_one()
                    == 1
                )

            command.upgrade(config, "0007")  # and forward again
            assert snapshot() == before
            assert set(WEB_TABLES) <= table_names(engine)
        finally:
            engine.dispose()


@pytest.fixture
def web_rows(cache_session: Session) -> Session:
    """One document, chunk and cache row in each kind of workspace, stored by the owner."""
    for workspace in (WEB, OTHER_WEB, SAMPLE, EVAL, REDTEAM):
        document = add_document(cache_session, workspace)
        cache_session.add(make_chunk(document))
        cache_session.add(cache_entry(workspace_id=workspace))
    cache_session.commit()
    return cache_session


def as_web_login(session: Session, workspace: str | None = None) -> None:
    """Act as the web app's login for the rest of the transaction. SET SESSION AUTHORIZATION
    changes session_user too, exactly as logging in as rag_web would."""
    session.execute(text(f"SET LOCAL SESSION AUTHORIZATION {WEB_ROLE}"))
    if workspace is not None:
        session.execute(text("SELECT set_config('app.workspace_id', :w, true)"), {"w": workspace})


def test_the_web_login_with_no_workspace_set_sees_no_rows(web_rows: Session) -> None:
    as_web_login(web_rows)
    assert web_rows.execute(text("SELECT session_user")).scalar_one() == WEB_ROLE
    assert counts(web_rows) == (0, 0, 0)
    web_rows.rollback()


def test_the_web_login_sees_only_its_own_workspace(web_rows: Session) -> None:
    as_web_login(web_rows, WEB)
    assert counts(web_rows) == (1, 1, 1)
    for other in (OTHER_WEB, SAMPLE, EVAL, REDTEAM):  # asked for by name
        assert counts(web_rows, f"WHERE workspace_id = '{other}'") == (0, 0, 0)
    web_rows.rollback()


@pytest.mark.parametrize("workspace", [EVAL, REDTEAM])
def test_the_web_login_never_sees_an_evaluation_workspace_even_scoped_to_it(
    web_rows: Session, workspace: str
) -> None:
    as_web_login(web_rows, workspace)
    assert counts(web_rows) == (0, 0, 0)
    web_rows.rollback()
    as_web_login(web_rows)
    scope_to_workspace(web_rows, workspace)  # switching to rag_app does not lift the bound
    assert web_rows.execute(text("SELECT current_user")).scalar_one() == SCOPED_ROLE
    assert counts(web_rows) == (0, 0, 0)
    web_rows.rollback()


@pytest.mark.parametrize("workspace", [EVAL, REDTEAM])
def test_the_web_login_cannot_change_or_delete_any_workspace_but_a_session_s(
    web_rows: Session, workspace: str
) -> None:
    for scope in (
        lambda s: as_web_login(s, workspace),
        lambda s: (as_web_login(s), scope_to_workspace(s, workspace)),
    ):
        scope(web_rows)
        changed = [
            web_rows.execute(
                text(f"DELETE FROM {t} WHERE workspace_id = :w"), {"w": workspace}
            ).rowcount
            for t in SECURED_TABLES
        ] + [
            web_rows.execute(
                text("UPDATE documents SET parser = 'changed' WHERE workspace_id = :w"),
                {"w": workspace},
            ).rowcount
        ]
        assert changed == [0, 0, 0, 0]
        web_rows.rollback()
        scope(web_rows)
        with pytest.raises(ProgrammingError, match="row-level security"):
            web_rows.execute(
                text(
                    "INSERT INTO documents (workspace_id, name, file_sha256, page_count, parser) "
                    "VALUES (:w, 'planted', 'x', 1, 'p')"
                ),
                {"w": workspace},
            )
        web_rows.rollback()
    assert counts(web_rows, f"WHERE workspace_id = '{workspace}'") == (1, 1, 1)  # all still there


def test_the_web_login_can_read_the_sample_but_not_change_or_delete_it(web_rows: Session) -> None:
    as_web_login(web_rows, SAMPLE)
    assert counts(web_rows) == (1, 1, 1)
    assert [web_rows.execute(text(f"DELETE FROM {t}")).rowcount for t in SECURED_TABLES] == [
        0,
        0,
        0,
    ]
    with pytest.raises(ProgrammingError, match="row-level security"):
        web_rows.execute(text("UPDATE documents SET parser = 'changed'"))
    web_rows.rollback()
    assert counts(web_rows, f"WHERE workspace_id = '{SAMPLE}'") == (1, 1, 1)


def test_the_web_login_can_change_and_delete_its_own_workspace(web_rows: Session) -> None:
    as_web_login(web_rows, WEB)
    assert web_rows.execute(text("UPDATE documents SET parser = 'changed'")).rowcount == 1
    deleted = [
        web_rows.execute(text(f"DELETE FROM {t}")).rowcount
        for t in ("chunks", "documents", "embedding_cache")
    ]
    assert deleted == [1, 1, 1]
    web_rows.rollback()


def test_the_web_tables_belong_to_the_web_login_only(web_rows: Session) -> None:
    as_web_login(web_rows)
    web_rows.execute(
        text(NEW_SESSION),
        {"w": WEB},
    )
    web_rows.execute(
        text("INSERT INTO ingest_jobs (workspace_id, file_name) VALUES (:w, 'a.pdf')"), {"w": WEB}
    )
    web_rows.execute(text("INSERT INTO web_spend (kind, reserved_usd) VALUES ('answer', 0.0115)"))
    assert [
        web_rows.execute(text(f"SELECT count(*) FROM {t}")).scalar_one() for t in WEB_TABLES
    ] == [1, 1, 1]
    web_rows.rollback()
    scope_to_workspace(web_rows, WEB)  # the owner's scoped role has no access to them
    with pytest.raises(ProgrammingError, match="permission denied"):
        web_rows.execute(text("SELECT count(*) FROM web_sessions"))
    web_rows.rollback()


@pytest.mark.parametrize(
    "workspace", ["web-sample", "web-" + "1" * 31, "web-" + "G" * 32, "eval-golden", ""]
)
def test_a_session_row_needs_a_session_workspace_id(web_rows: Session, workspace: str) -> None:
    with pytest.raises(IntegrityError, match="ck_web_sessions_workspace"):
        web_rows.execute(
            text(NEW_SESSION),
            {"w": workspace},
        )
    web_rows.rollback()


def test_a_spend_row_is_settled_with_both_its_amount_and_time_or_neither(web_rows: Session) -> None:
    with pytest.raises(IntegrityError, match="ck_web_spend_settled"):
        web_rows.execute(
            text("INSERT INTO web_spend (kind, reserved_usd, spent_usd) VALUES ('answer', 1, 1)")
        )
    web_rows.rollback()


# --- the web login's password --------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("", "APP_DATABASE_URL is not set"),
        ("postgresql://rag:averylongpassword1@127.0.0.1:5440/rag", "must log in as rag_web"),
        ("postgresql://rag_web:<a password>@127.0.0.1:5440/rag", "placeholder"),
        ("postgresql://rag_web:short@127.0.0.1:5440/rag", "at least 16"),
        ("postgresql://rag_web:averylongpässword1@127.0.0.1:5440/rag", "printable ASCII"),
    ],
)
def test_the_web_password_is_checked_and_never_shown(url: str, message: str) -> None:
    settings = Settings(_env_file=None, app_database_url=url or None)
    with pytest.raises(MissingSettingError, match=message) as caught:
        web_password(settings)
    secret = url.split(":")[2].split("@")[0] if url.count(":") >= 3 else ""
    assert not secret or secret not in str(caught.value)


def test_the_web_password_is_read_from_the_url() -> None:
    url = "postgresql://rag_web:Abc%40defghijklmnop1@127.0.0.1:5440/rag"
    assert web_password(Settings(_env_file=None, app_database_url=url)) == "Abc@defghijklmnop1"


def test_the_password_is_sent_only_as_its_hash_and_logs_in() -> None:
    """A throwaway login role gets a password through set_role_password, then logs in with it
    over the network, as the web app will; a wrong password is refused."""
    try:
        owner = database_url().render_as_string(hide_password=False).replace("+psycopg", "", 1)
        admin = psycopg.connect(owner, autocommit=True)
    except (MissingSettingError, psycopg.OperationalError):
        pytest.skip("no database to test against")
    role = f"rag_pw_test_{uuid.uuid4().hex[:8]}"
    password = "Test-password-" + uuid.uuid4().hex
    statements: list[str] = []
    try:
        admin.execute(f"CREATE ROLE {role} LOGIN")
        admin.add_notice_handler(lambda n: None)
        original = admin.execute

        def recording(query, params=None, **kwargs):
            statements.append(query.as_string(admin) if hasattr(query, "as_string") else str(query))
            return original(query, params, **kwargs)

        admin.execute = recording  # type: ignore[method-assign]
        set_role_password(admin, role, password)
        admin.execute = original  # type: ignore[method-assign]
        assert any("SCRAM-SHA-256$4096:" in s for s in statements)
        assert not any(password in s for s in statements)  # the password never left the process
        login = make_url(owner).set(username=role, password=password)
        with psycopg.connect(
            login.render_as_string(hide_password=False), connect_timeout=10
        ) as conn:
            assert conn.execute("SELECT current_user").fetchone()[0] == role
        with pytest.raises(psycopg.OperationalError):
            wrong = login.set(password=password + "x")
            psycopg.connect(wrong.render_as_string(hide_password=False), connect_timeout=10)
    finally:
        admin.execute(f"DROP ROLE IF EXISTS {role}")
        admin.close()


def test_setting_the_password_of_a_role_that_does_not_exist_says_what_to_run() -> None:
    try:
        owner = database_url().render_as_string(hide_password=False).replace("+psycopg", "", 1)
        admin = psycopg.connect(owner, autocommit=True)
    except (MissingSettingError, psycopg.OperationalError):
        pytest.skip("no database to test against")
    with admin, pytest.raises(MissingSettingError, match="alembic upgrade head"):
        set_role_password(admin, "rag_no_such_role", "x" * 20)


def test_the_password_command_prints_no_secret(monkeypatch, capsys) -> None:
    password = "Never-printed-" + "q" * 10
    settings = Settings(
        _env_file=None, app_database_url=f"postgresql://rag_web:{password}@127.0.0.1:5440/rag"
    )
    monkeypatch.setattr(db_module, "get_settings", lambda: settings)
    monkeypatch.setattr(db_module, "connect", lambda: (_ for _ in ()).throw(OSError(password)))
    assert db_module.main(["set-web-password"]) == 1
    out = capsys.readouterr()
    assert password not in out.out + out.err
    assert "OSError" in out.out
