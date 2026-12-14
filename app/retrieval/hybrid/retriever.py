"""Hybrid retriever: ask several retrievers, fuse their rankings with RRF."""
import logging   # one log line per query: candidates per retriever, overlap, latency
import time      # perf_counter() for latency

from app.retrieval.base import Retriever                         # protocol every sub-retriever follows
from app.retrieval.hybrid.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion   # the merge algorithm
from app.retrieval.schemas import RetrievedChunk                 # result type

logger = logging.getLogger(__name__)   # logger named "app.retrieval.hybrid.retriever"


class HybridRetriever:
    """Combines several retrievers (e.g. vector + BM25) into one ranking."""

    def __init__(
        self,
        retrievers: dict[str, Retriever],
        top_k: int = 4,
        candidate_k: int = 10,
        rrf_k: int = DEFAULT_RRF_K,
        weights: dict[str, float] | None = None,
    ) -> None:
        # ---- validate configuration once ----
        if not retrievers:
            raise ValueError("at least one retriever is required")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k (fetch at least as many as we return)")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        weights = weights or {}
        unknown = set(weights) - set(retrievers)
        if unknown:
            raise ValueError(f"weights given for unknown retrievers: {sorted(unknown)}")
        if any(w <= 0 for w in weights.values()):
            raise ValueError("weights must be > 0")

        self.retrievers = dict(retrievers)                    # name -> retriever
        # Every retriever gets a weight; missing ones default to 1.0.
        self.weights = {name: weights.get(name, 1.0) for name in self.retrievers}
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Get candidates from every retriever, fuse with RRF, return the best top_k."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        k = top_k or self.top_k
        depth = max(self.candidate_k, k)     # never fetch fewer candidates than we must return
        start = time.perf_counter()

        # 1) Each retriever applies its OWN threshold and the same source filter.
        ranked = {
            name: retriever.retrieve(query, sources=sources, top_k=depth)
            for name, retriever in self.retrievers.items()
        }

        # 2) Merge the rankings by position, then keep the best k.
        fused = reciprocal_rank_fusion(ranked, weights=self.weights, k=self.rrf_k)[:k]

        # 3) Log how many candidates each side produced and how often they agreed.
        overlap = sum(1 for chunk in fused if len(chunk.found_by) > 1)
        logger.info(
            "Hybrid retrieval | candidates=%s kept=%d agreed=%d top=%s latency_ms=%.0f",
            {name: len(chunks) for name, chunks in ranked.items()},
            len(fused), overlap,
            fused[0].chunk_id if fused else "n/a",
            (time.perf_counter() - start) * 1000,
        )
        return fused