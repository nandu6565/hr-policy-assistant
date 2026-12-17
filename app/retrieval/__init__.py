"""Retrieval package: find the chunks most relevant to a question."""
from app.retrieval.base import Retriever                                   # the common interface
from app.retrieval.bm25 import BM25Index, BM25Retriever, tokenize          # keyword retrieval (Step 9)
from app.retrieval.factory import create_retriever, get_retriever          # build by mode / cached app retriever
from app.retrieval.filters import build_source_filter, normalize_sources   # source filtering helpers
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion   # hybrid retrieval (Step 10)
from app.retrieval.schemas import RetrievedChunk                           # result type for every retriever
from app.retrieval.vector import VectorRetriever                           # semantic retrieval (Step 7)
from app.retrieval.rerank import (    # reranking (Step 11)
    CrossEncoderScorer,               # real scorer: wraps a sentence-transformers CrossEncoder
    RerankingRetriever,               # wraps any retriever and re-orders its candidates
    Scorer,                           # protocol: (query, texts) -> relevance scores
    get_scorer,                       # cached app scorer built from settings
)
from app.retrieval.compress import CompressingRetriever   # shortens chunks to relevant sentences (Step 12)
from app.retrieval.expand import ExpandingRetriever   # searches several rewrites and fuses rankings (Step 15)
from app.retrieval.parent import ParentChildRetriever, ParentStore   # child-to-section swap (Step 16)

__all__ = [
    "Retriever", "RetrievedChunk",
    "VectorRetriever", "BM25Retriever", "BM25Index", "tokenize",
    "HybridRetriever", "reciprocal_rank_fusion",
    "create_retriever", "get_retriever",
    "build_source_filter", "normalize_sources",
    "RerankingRetriever", "Scorer", "CrossEncoderScorer", "get_scorer","CompressingRetriever", "ExpandingRetriever",
    "ParentChildRetriever", "ParentStore"
]