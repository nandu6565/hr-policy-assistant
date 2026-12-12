"""Schemas for POST /search (retrieval only, no LLM)."""
from pydantic import BaseModel, Field

from app.api.schemas.common import Question
from app.retrieval import RetrievedChunk


class SearchRequest(BaseModel):
    question: Question
    top_k: int | None = Field(default=None, ge=1, le=20,
                              description="results to return (default from settings)")
    sources: list[str] | None = Field(default=None,
                                      examples=[["leave_policy.md"]],
                                      description="restrict search to these files")


class SearchHit(BaseModel):
    chunk_id: str
    citation: str
    score: float
    text: str

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "SearchHit":
        """Convert the internal result type into the public API shape."""
        return cls(chunk_id=chunk.chunk_id, citation=chunk.citation,
                   score=chunk.score, text=chunk.text)


class SearchResponse(BaseModel):
    question: str
    hits: list[SearchHit]
    latency_ms: int