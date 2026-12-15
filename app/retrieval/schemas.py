"""The result type every retriever returns."""
from dataclasses import dataclass   # auto __init__/__repr__/__eq__ for plain data classes

from langchain_core.documents import Document   # LangChain's text + metadata container (input type)


@dataclass(frozen=True)   # frozen -> read-only: later steps can't mutate shared results
class RetrievedChunk:
    """One retrieved chunk with its relevance score (higher = more relevant).

    NOTE: the score scale depends on the retriever:
      - vector: cosine similarity, roughly 0..1
      - bm25:   unbounded keyword score (e.g. 0.4 .. 12.0)
      - hybrid: RRF score, small values (e.g. 0.016 .. 0.033 with k=60)
    Only compare scores produced by the SAME retriever for the SAME query.
      - reranked: cross-encoder relevance, 0..1 (comparable across queries; can be thresholded)
    """
    chunk_id: str
    text: str
    source: str      # file name, e.g. "leave_policy.md"
    title: str       # document title from the "# " heading
    section: str     # section from the "## " heading ("" if none)
    score: float     # relevance score (scale depends on retriever, see above)
    found_by: tuple[str, ...] = ()   # retrievers that returned this chunk, e.g. ("vector", "bm25")
                                     # (filled by hybrid fusion; empty for single retrievers)

    @property
    def citation(self) -> str:
        """Human-readable reference used in answers, e.g. 'leave_policy.md › Sick Leave'."""
        return f"{self.source} › {self.section}" if self.section else self.source

    @classmethod
    def from_document(cls, doc: Document, score: float) -> "RetrievedChunk":
        """Build from a Document plus an already-computed relevance score (e.g. BM25)."""
        meta = doc.metadata
        return cls(
            chunk_id=str(meta.get("chunk_id", "")),
            text=doc.page_content,
            source=str(meta.get("source", "unknown")),
            title=str(meta.get("title", "")),
            section=str(meta.get("section", "")),
            score=round(float(score), 4),          # readable logs / API values
        )

    @classmethod
    def from_scored_document(cls, doc: Document, distance: float) -> "RetrievedChunk":
        """Convert a (Document, cosine distance) pair from Chroma into a RetrievedChunk."""
        # THE one place cosine distance becomes similarity (higher = better).
        return cls.from_document(doc, score=1.0 - float(distance))