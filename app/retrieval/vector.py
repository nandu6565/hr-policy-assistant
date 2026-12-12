"""Semantic (embedding-based) retrieval over ChromaDB."""
import logging
import time

from langchain_chroma import Chroma

from app.retrieval.filters import build_source_filter
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Find chunks whose embeddings are closest to the question's embedding."""

    def __init__(self, store: Chroma, top_k: int = 4, min_score: float = 0.5) -> None:
        # Validate config once, at construction, instead of on every query.
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1 (cosine similarity)")
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query, search Chroma, convert to scores, drop weak matches."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        k = top_k or self.top_k
        where = build_source_filter(sources)
        start = time.perf_counter()

        # Chroma embeds the query with the SAME model used at indexing time,
        # finds the k nearest vectors (optionally pre-filtered by metadata),
        # and returns (Document, cosine distance) pairs, nearest first.
        results = self.store.similarity_search_with_score(query, k=k, filter=where)

        chunks = [RetrievedChunk.from_scored_document(doc, dist) for doc, dist in results]
        kept = [chunk for chunk in chunks if chunk.score >= self.min_score]

        logger.info(
            "Vector retrieval | k=%d filter=%s found=%d kept=%d top_score=%s latency_ms=%d",
            k, where, len(chunks), len(kept),
            f"{chunks[0].score:.3f}" if chunks else "n/a",
            (time.perf_counter() - start) * 1000,
        )
        return kept