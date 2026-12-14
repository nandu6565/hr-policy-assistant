"""Hybrid retrieval: fuse rankings from several retrievers with Reciprocal Rank Fusion."""
from app.retrieval.hybrid.fusion import reciprocal_rank_fusion   # the merging algorithm (pure function)
from app.retrieval.hybrid.retriever import HybridRetriever      # Retriever-protocol wrapper around it

__all__ = ["reciprocal_rank_fusion", "HybridRetriever"]