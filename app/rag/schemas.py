"""Result types produced by the RAG pipeline."""
from dataclasses import dataclass, field   # dataclass: auto __init__/__repr__/__eq__ for data classes
                                           # field: per-instance defaults, e.g. field(default_factory=list)
                                           #        (a plain `= []` would be shared by ALL instances)

from app.retrieval import RetrievedChunk   # Step 7's result type: each Citation points to one of these

@dataclass(frozen=True)
class Citation:
    """A single source of information for a RAG answer.

    Each citation points to one chunk of text in the retriever's index.
    
    One [n] marker in the answer, resolved to the chunk it refers to.
    """
    number: int                 # the n in "[n]" exactly as it appears in the answer text
    chunk: RetrievedChunk       # the excerpt that number pointed to in the prompt
    
    @property
    def label(self) -> str:
        """Human-readable source, e.g. 'leave_policy.md › Sick Leave'."""
        # Reuse the citation format defined once in RetrievedChunk (Step 7).
        return self.chunk.citation
    
@dataclass(frozen=True)
class RagAnswer:
    """The final answer produced by the RAG pipeline.

    The answer text may contain [n] markers that refer to the citations list.
    
    Final answer plus everything needed to show and audit it.
    """
    answer: str                                                 # text shown to the user (keeps [n] markers)
    citations: list[Citation] = field(default_factory=list)     # fresh empty list per instance
    grounded: bool = False                                      # True only if backed by >= 1 valid citation
    retrieved: int = 0                                          # excerpts actually sent to the LLM
    degraded: bool = False  # True when the LLM was unavailable and the answer is retrieved text, not a generated reply