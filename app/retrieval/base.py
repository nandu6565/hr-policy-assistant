"""The interface every retriever implements (vector, BM25, hybrid, ...)."""
from typing import Protocol

from app.retrieval.schemas import RetrievedChunk


class Retriever(Protocol):
    """Anything with this retrieve() method can be used by the API and RAG pipeline."""

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return chunks for `query`, best first.

        sources: optional list of file names to restrict the search to.
        top_k:   optional override of the retriever's default result count.
        """
        ...