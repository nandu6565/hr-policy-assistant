"""The result type every retriever returns."""

from dataclasses import dataclass
from langchain_core.documents import Document

@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved chunk with its relevance score (higher = more relevant)."""
    chunk_id: str
    text: str
    source: str         # file name, e.g. "leave_policy.md"
    title: str          # document title from the "# " heading
    section: str        # section from the "## " heading ("" if none)
    score: float        # cosine similarity: 1.0 = identical meaning
    
    @property
    def citation(self) -> str:
        """Human-readable reference used in answers, e.g. 'leave_policy.md › Sick Leave'."""
        return f"{self.source} › {self.section}" if self.section else self.source
    
    @classmethod
    def from_scored_document(cls, doc: Document, distance: float) -> "RetrievedChunk":
        """Convert a (Document, cosine distance) pair from Chroma into a RetrievedChunk."""
        meta = doc.metadata
        return cls(
            chunk_id=str(meta.get("chunk_id", "")),
            text=doc.page_content,
            source=str(meta.get("source", "unknown")),
            title=str(meta.get("title", "")),
            section=str(meta.get("section", "")),
            # THE one place distance becomes similarity. Downstream code only sees "score".
            score=round(1.0 - float(distance), 4),
        )