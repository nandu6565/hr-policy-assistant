"""Build the app's retriever from settings (the single place that chooses the strategy)."""
from functools import lru_cache   # build the retriever once per process
from typing import Literal        # the allowed retrieval modes

from langchain_chroma import Chroma   # vector store type (both modes read from it)

from app.core import get_settings                      # RETRIEVAL_MODE, thresholds, top_k
from app.retrieval.base import Retriever               # return type: the common protocol
from app.retrieval.bm25 import (
    BM25Index,                   # keyword scoring over the corpus
    BM25Retriever,               # keyword retriever
    load_documents_from_store,   # corpus = the chunks stored in ChromaDB
)
from app.retrieval.vector import VectorRetriever       # semantic retriever
from app.vectorstore import get_vector_store           # cached Chroma store (Step 6)

RetrievalMode = Literal["vector", "bm25"]


def create_retriever(
    mode: RetrievalMode,
    store: Chroma,
    top_k: int = 4,
    vector_min_score: float = 0.5,
    bm25_min_score: float = 0.0,
) -> Retriever:
    """Build a retriever of the requested type (pure function: easy to test)."""
    if mode == "vector":
        return VectorRetriever(store, top_k=top_k, min_score=vector_min_score)
    if mode == "bm25":
        # Build the keyword index from exactly the chunks stored in Chroma.
        index = BM25Index(load_documents_from_store(store))
        return BM25Retriever(index, top_k=top_k, min_score=bm25_min_score)
    raise ValueError(f"unknown retrieval mode: {mode!r}")


@lru_cache
def get_retriever() -> Retriever:
    """App-wide retriever chosen by RETRIEVAL_MODE, cached for the process lifetime."""
    settings = get_settings()
    return create_retriever(
        mode=settings.retrieval_mode,
        store=get_vector_store(),
        top_k=settings.retrieval_top_k,
        vector_min_score=settings.retrieval_min_score,
        bm25_min_score=settings.bm25_min_score,
    )