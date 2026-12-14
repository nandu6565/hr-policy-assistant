"""Schemas for POST /search (retrieval only, no LLM)."""
from pydantic import BaseModel, Field   # BaseModel: validated models; Field: limits, defaults, docs

from app.api.schemas.common import Question   # shared question type: trimmed, 1-2000 chars, not blank
from app.retrieval import RetrievedChunk      # internal result type we convert to SearchHit


class SearchRequest(BaseModel):
    """Body of POST /search."""
    question: Question
    top_k: int | None = Field(default=None, ge=1, le=20,
                              description="results to return (default from settings)")
    sources: list[str] | None = Field(default=None, examples=[["leave_policy.md"]],
                                      description="restrict search to these files")


class SearchHit(BaseModel):
    """One retrieved chunk in the public API shape."""
    chunk_id: str
    citation: str                 # e.g. "leave_policy.md › Sick Leave"
    score: float                  # scale depends on RETRIEVAL_MODE (cosine / BM25 / RRF)
    found_by: list[str] = Field(default_factory=list,
                                description="retrievers that found this chunk (hybrid mode)")
    text: str

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "SearchHit":
        """The single place that maps the internal RetrievedChunk to the public shape."""
        return cls(chunk_id=chunk.chunk_id, citation=chunk.citation, score=chunk.score,
                   found_by=list(chunk.found_by), text=chunk.text)


class SearchResponse(BaseModel):
    """Body returned by POST /search."""
    question: str
    hits: list[SearchHit]
    latency_ms: int