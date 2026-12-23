"""Schemas for POST /chat (grounded RAG answers)."""
from pydantic import BaseModel, Field   # BaseModel: validated request/response classes
                                        # Field: defaults, examples and descriptions shown in /docs

from app.api.schemas.common import Question   # shared question type: trimmed, 1-2000 chars, not blank
from app.rag import Citation                  # internal citation type we convert into CitationOut


class ChatRequest(BaseModel):
    """Body of POST /chat."""
    question: Question                                   # validated by the shared Question type
    sources: list[str] | None = Field(
        default=None,                                    # None -> search all policy files
        examples=[["leave_policy.md"]],                  # pre-filled example in Swagger /docs
        description="optionally restrict to these policy files",
    )


class CitationOut(BaseModel):
    """Public shape of one citation (stable API contract, separate from internal types)."""
    number: int          # matches the [n] marker in the answer text (UI links them)
    citation: str        # e.g. "leave_policy.md › Sick Leave"
    chunk_id: str        # for debugging / feedback ("this source was wrong")
    score: float         # retrieval similarity of the cited chunk

    @classmethod
    def from_citation(cls, citation: Citation) -> "CitationOut":
        """The single place that maps the internal Citation to the public shape."""
        return cls(number=citation.number, citation=citation.label,
                   chunk_id=citation.chunk.chunk_id, score=citation.chunk.score)


class ChatResponse(BaseModel):
    """Body returned by POST /chat."""
    answer: str                    # answer text with [n] markers
    grounded: bool                 # True only if backed by at least one valid citation
    citations: list[CitationOut]   # resolved sources, in order of first appearance
    model: str                     # which LLM produced the answer
    latency_ms: int                # end-to-end time for this request
    cached: bool = False           # True when the answer was served from the cache instead of the pipeline
    degraded: bool = False  # True when the reply is retrieved text because the LLM was unavailable