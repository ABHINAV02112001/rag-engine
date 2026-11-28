"""Shared data types. Every pipeline, now and later, returns these."""

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """One piece of a document that the pipeline retrieved for a question."""

    document: str
    # 1-based positions of the PDF pages this chunk covers.
    pages: list[int] = Field(min_length=1)
    # 1 is the best-ranked chunk.
    rank: int = Field(ge=1)


class Answer(BaseModel):
    """What a pipeline returns for one question."""

    text: str
    # True when the system declined to answer because the evidence was weak.
    abstained: bool = False
    # Retrieved chunks, best first.
    chunks: list[RetrievedChunk] = Field(default_factory=list)
