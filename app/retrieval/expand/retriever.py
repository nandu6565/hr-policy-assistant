"""ExpandingRetriever: search the original question plus its rewrites, then fuse the rankings."""
import logging                                     # warn on rewrite failures; log latency and counts
import time                                        # measure how long expansion and fusion take

from app.retrieval.base import Retriever                                    # the wrapped first-stage retriever
from app.retrieval.expand.expanders import QueryExpander                   # produces the extra queries
from app.retrieval.expand.fusion import DEFAULT_QUERY_RRF_K, fuse_query_results   # merges the rankings
from app.retrieval.schemas import RetrievedChunk                           # result type

logger = logging.getLogger(__name__)   # logger named "app.retrieval.expand.retriever"


class ExpandingRetriever:
    """Decorator: runs the wrapped retriever once per query variant and fuses the results."""

    def __init__(
        self,
        base: Retriever,
        expander: QueryExpander,
        top_k: int = 4,
        candidate_k: int = 10,
        rrf_k: int = DEFAULT_QUERY_RRF_K,
    ) -> None:
        # ---- validate configuration once ----
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k")
        self.base = base                  # the first-stage retriever (hybrid by default)
        self.expander = expander          # produces the rewrites
        self.top_k = top_k                # results returned after fusion
        self.candidate_k = candidate_k    # results fetched per query before fusion
        self.rrf_k = rrf_k                # RRF damping constant

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Search the original question and each rewrite, then fuse the rankings into one list."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        k = top_k or self.top_k
        start = time.perf_counter()

        # 1) Ask for rewrites. A failure must never break search, so fall back to the original query.
        try:
            extra = self.expander.expand(query)
        except Exception:   # deliberately broad: any LLM or network failure degrades gracefully
            logger.warning("Expand | rewrite failed, searching with the original query only", exc_info=True)
            extra = []

        # 2) The original question always goes first. Blank and repeated rewrites are dropped.
        queries = _unique([query] + [q.strip() for q in extra if q and q.strip()])

        # 3) Search every variant with the same first-stage retriever.
        result_lists = [self.base.retrieve(q, sources=sources, top_k=self.candidate_k) for q in queries]

        # 4) Fuse the rankings so chunks found by several queries rise to the top.
        fused = fuse_query_results(result_lists, k, self.rrf_k)

        logger.info(
            "Expand | queries=%d candidates=%d kept=%d latency_ms=%.0f",
            len(queries), sum(len(r) for r in result_lists), len(fused),
            (time.perf_counter() - start) * 1000,
        )
        return fused


def _unique(queries: list[str]) -> list[str]:
    """Drop repeats (ignoring case), keeping the first occurrence so the original question stays first."""
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique