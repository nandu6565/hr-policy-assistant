"""RerankingRetriever: fetch candidates from any retriever, re-score them, keep the best."""
import logging                   # one log line per query (before/after top chunk, latency)
import time                      # perf_counter() for latency
from dataclasses import replace  # copy frozen RetrievedChunk objects with a new score

from app.retrieval.base import Retriever               # protocol: the wrapped first-stage retriever
from app.retrieval.rerank.scorer import Scorer         # protocol: the relevance scorer
from app.retrieval.schemas import RetrievedChunk       # result type

logger = logging.getLogger(__name__)   # logger named "app.retrieval.rerank.retriever"


class RerankingRetriever:
    """Second stage: re-order a first-stage retriever's candidates by cross-encoder relevance."""

    def __init__(
        self,
        base: Retriever,
        scorer: Scorer,
        top_k: int = 4,
        candidate_k: int = 10,
        min_score: float = 0.0,
    ) -> None:
        # ---- validate configuration once ----
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k (rerank at least as many as we return)")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1 (sigmoid relevance)")
        self.base = base
        self.scorer = scorer
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Get candidates, score each (question, chunk) pair, sort, threshold, cut."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        k = top_k or self.top_k
        depth = max(self.candidate_k, k)
        start = time.perf_counter()

        # 1) First stage: cheap, broad candidate set (hybrid by default).
        candidates = self.base.retrieve(query, sources=sources, top_k=depth)
        if not candidates:
            # Nothing passed the first-stage thresholds -> don't run the model at all.
            logger.info("Rerank | no candidates -> skipped")
            return []

        # 2) Second stage: expensive, precise scoring of each (question, chunk) pair.
        scores = self.scorer.score(query, [chunk.text for chunk in candidates])
        if len(scores) != len(candidates):
            raise RuntimeError("scorer returned a different number of scores than candidates")

        # 3) Replace the first-stage score (RRF/cosine/BM25) with the reranker's relevance.
        rescored = [replace(chunk, score=round(score, 4)) for chunk, score in zip(candidates, scores)]
        rescored.sort(key=lambda c: (-c.score, c.chunk_id))   # best first; deterministic ties

        # 4) Drop weak chunks, keep the best k.
        kept = [chunk for chunk in rescored if chunk.score >= self.min_score][:k]

        logger.info(
            "Rerank | candidates=%d kept=%d top_before=%s top_after=%s top_score=%s latency_ms=%.0f",
            len(candidates), len(kept), candidates[0].chunk_id,
            kept[0].chunk_id if kept else "n/a",
            f"{kept[0].score:.3f}" if kept else "n/a",
            (time.perf_counter() - start) * 1000,
        )
        return kept