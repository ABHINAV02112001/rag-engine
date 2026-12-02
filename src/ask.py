"""Ask a question about the stored documents: ``uv run python -m src.ask --workspace NAME "..."``.

Prints the answer and the passages it was based on (document and pages, or document and section
for files without pages; the section headings are shown, the passage text never). The sources
are the retrieved passages that were given to the model; the naive Phase 1 pipeline does not
check that the answer is supported by them. The question, the passage text and the keys are never
printed or logged. If no question is given on the command line it is read from standard input,
which keeps it out of your shell history.

Each question costs the embedding of the question plus one call to the answer model, roughly half
a cent with the default model.
"""

import argparse
import sys

from sqlalchemy import func, inspect, select, text

from src.common.config import MissingSettingError, get_settings
from src.common.db import make_engine, make_session_factory
from src.common.models import Chunk
from src.generation.answer import format_source
from src.generation.llm import LLMError, OpenAILLM
from src.generation.naive import TOP_K, NaivePipeline
from src.ingestion.chunking import EMBEDDING_MODEL
from src.ingestion.embedder import EmbeddingError, OpenAIEmbedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a question about the stored documents.")
    parser.add_argument("question", nargs="?", help="the question (or pipe it in)")
    parser.add_argument("--workspace", required=True, help="which documents to search")
    parser.add_argument("-k", type=int, default=TOP_K, help="passages to retrieve (default 5)")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")

    question = args.question if args.question is not None else sys.stdin.read()
    if not question.strip():
        print("Give a question as an argument, or pipe it in.")
        return 2

    settings = get_settings()
    if settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set in .env")
        return 2

    try:
        engine = make_engine()
    except MissingSettingError as exc:
        print(exc)
        return 2
    sessions = make_session_factory(engine)
    try:
        with sessions() as session:
            session.execute(text("SELECT 1"))
            stored = session.scalar(
                select(func.count())
                .select_from(Chunk)
                # Only the vectors this command searches with: another model's rows do not count.
                .where(
                    Chunk.workspace_id == args.workspace, Chunk.embedding_model == EMBEDDING_MODEL
                )
            )
    except Exception as exc:
        print(
            f"cannot reach the database: {type(exc).__name__} (is it running? docker compose up -d)"
        )
        return 2
    if "section" not in {c["name"] for c in inspect(engine).get_columns("chunks")}:
        print("the database is behind this version of the code: run  uv run alembic upgrade head")
        return 2
    if not stored:
        print(f"No documents are stored in workspace '{args.workspace}'.")
        return 2

    pipeline = NaivePipeline(
        session_factory=sessions,
        workspace_id=args.workspace,
        embedder=OpenAIEmbedder(settings.openai_api_key),
        llm=OpenAILLM(
            settings.openai_api_key, settings.answer_model, settings.answer_reasoning_effort
        ),
        k=args.k,
    )
    try:
        reply = pipeline.respond(question)
    except (EmbeddingError, LLMError) as exc:
        print(f"could not answer: {exc}")
        return 1
    except Exception as exc:
        print(f"could not answer: {type(exc).__name__}")
        return 1

    print(reply.answer.text)
    print("\nPassages the answer was based on (not verified against the answer):")
    for hit in reply.hits:
        print(f"  {hit.rank}. {format_source(hit)}  (distance {hit.distance:.3f})")
    usage, cost = pipeline.usage, pipeline.cost_so_far()
    cost_text = f"about ${cost:.4f}" if cost is not None else "cost unknown for this model"
    print(
        f"\n{settings.answer_model}: {usage.llm_input_tokens:,} tokens in, "
        f"{usage.llm_output_tokens:,} out; {cost_text} for this question"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
