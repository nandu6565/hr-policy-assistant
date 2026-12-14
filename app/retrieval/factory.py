"""Build the app's retriever from settings (the single place that chooses the strategy)."""
from functools import lru_cache   # build the retriever once per process
from typing import Literal        # the allowed retrieval modes

from langchain_chroma import Chroma   # vector store type (all modes read from it)

from app.core import get_settings                      # RETRIEVAL_MODE, thresholds, hybrid settings
from app.retrieval.base import Retriever               # return type: the common protocol
from app.retrieval.bm25 import (
    BM25Index,                   # keyword scoring over the corpus
    BM25Retriever,               # keyword retriever
    load_documents_from_store,   # corpus = the chunks stored in ChromaDB
)
from app.retrieval.hybrid import HybridRetriever       # fuses several retrievers with RRF
from app.retrieval.vector import VectorRetriever       # semantic retriever
from app.vectorstore import get_vector_store           # cached Chroma store (Step 6)

RetrievalMode = Literal["vector", "bm25", "hybrid"]


def _vector(store: Chroma, top_k: int, min_score: float) -> VectorRetriever:
    """Semantic retriever over the Chroma collection."""
    return VectorRetriever(store, top_k=top_k, min_score=min_score)


def _bm25(store: Chroma, top_k: int, min_score: float) -> BM25Retriever:
    """Keyword retriever whose corpus is exactly the chunks stored in Chroma."""
    return BM25Retriever(BM25Index(load_documents_from_store(store)), top_k=top_k, min_score=min_score)


def create_retriever(
    mode: RetrievalMode,
    store: Chroma,
    top_k: int = 4,
    vector_min_score: float = 0.55,
    bm25_min_score: float = 0.0,
    candidate_k: int = 10,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> Retriever:
    """Build a retriever of the requested type (pure function: easy to test)."""
    if mode == "vector":
        return _vector(store, top_k, vector_min_score)
    if mode == "bm25":
        return _bm25(store, top_k, bm25_min_score)
    if mode == "hybrid":
        # Sub-retrievers fetch `candidate_k` each; the hybrid cuts the fused list to `top_k`.
        return HybridRetriever(
            retrievers={
                "vector": _vector(store, candidate_k, vector_min_score),
                "bm25": _bm25(store, candidate_k, bm25_min_score),
            },
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            weights={"vector": vector_weight, "bm25": bm25_weight},
        )
    raise ValueError(f"unknown retrieval mode: {mode!r}")


@lru_cache
def get_retriever() -> Retriever:
    """App-wide retriever chosen by RETRIEVAL_MODE, cached for the process lifetime."""
    s = get_settings()
    return create_retriever(
        mode=s.retrieval_mode,
        store=get_vector_store(),
        top_k=s.retrieval_top_k,
        vector_min_score=s.retrieval_min_score,
        bm25_min_score=s.bm25_min_score,
        candidate_k=s.hybrid_candidate_k,
        rrf_k=s.rrf_k,
        vector_weight=s.hybrid_vector_weight,
        bm25_weight=s.hybrid_bm25_weight,
    )