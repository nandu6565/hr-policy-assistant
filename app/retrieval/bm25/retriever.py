"""BM25 keyword retriever implementing the Retriever protocol."""
import logging   # one log line per query (found/kept counts, top score, latency)
import time      # perf_counter() for latency

from app.retrieval.bm25.index import BM25Index      # does the actual scoring
from app.retrieval.filters import normalize_sources  # same source-cleaning rules as vector search
from app.retrieval.schemas import RetrievedChunk     # common result type for all retrievers

logger = logging.getLogger(__name__)   # logger named "app.retrieval.bm25.retriever"


class BM25Retriever:
    """Find chunks that share the query's (rare) words."""

    def __init__(self, index: BM25Index, top_k: int = 4, min_score: float = 0.0) -> None:
        # Validate configuration once, at construction.
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if min_score < 0:
            raise ValueError("min_score must be >= 0 (BM25 scores are never negative here)")
        self.index = index
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score all chunks, keep those above min_score (and in `sources`), best first."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        k = top_k or self.top_k
        allowed = set(normalize_sources(sources))   # empty set = no filter
        start = time.perf_counter()

        results: list[RetrievedChunk] = []
        for doc, score in self.index.score(query):  # already sorted best-first
            if score <= self.min_score:
                break                               # every remaining chunk scores even lower
            if allowed and doc.metadata.get("source") not in allowed:
                continue                            # outside the requested files
            results.append(RetrievedChunk.from_document(doc, score))
            if len(results) == k:
                break                               # we have enough

        logger.info(
            "BM25 retrieval | k=%d sources=%s kept=%d top_score=%s latency_ms=%.0f",
            k, sorted(allowed) or None, len(results),
            f"{results[0].score:.3f}" if results else "n/a",
            (time.perf_counter() - start) * 1000,
        )
        return results