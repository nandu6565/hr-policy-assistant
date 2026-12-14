"""Retrieval package: find the chunks most relevant to a question."""
from app.retrieval.base import Retriever                                   # the common interface
from app.retrieval.bm25 import BM25Index, BM25Retriever, tokenize          # keyword retrieval (Step 9)
from app.retrieval.factory import create_retriever, get_retriever          # build by mode / cached app retriever
from app.retrieval.filters import build_source_filter, normalize_sources   # source filtering helpers
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion   # hybrid retrieval (Step 10)
from app.retrieval.schemas import RetrievedChunk                           # result type for every retriever
from app.retrieval.vector import VectorRetriever                           # semantic retrieval (Step 7)

__all__ = [
    "Retriever", "RetrievedChunk",
    "VectorRetriever", "BM25Retriever", "BM25Index", "tokenize",
    "HybridRetriever", "reciprocal_rank_fusion",
    "create_retriever", "get_retriever",
    "build_source_filter", "normalize_sources",
]