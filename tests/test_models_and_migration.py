import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.orm import Session

from src.common.db import make_engine
from src.common.models import EMBEDDING_DIMENSIONS, Base, Chunk, Document
from tests.conftest import alembic_config, temporary_database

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
