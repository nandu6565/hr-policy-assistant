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

from app.retrieval.rerank import RerankingRetriever, Scorer, get_scorer   # optional reranking wrapper
from app.retrieval.compress import CompressingRetriever   # optional sentence-level compression wrapper

from app.llm.client import get_llm                                             # the Groq chat model (ASSUMPTION: no arguments)
from app.retrieval.expand import ExpandingRetriever, QueryExpander, build_expander   # query expansion (Step 15)

from app.retrieval.parent import ParentChildRetriever, ParentStore   # parent-child stage (Step 16)

RetrievalMode = Literal["vector", "bm25", "hybrid"]


def _vector(store: Chroma, top_k: int, min_score: float) -> VectorRetriever:
    """Semantic retriever over the Chroma collection."""
    return VectorRetriever(store, top_k=top_k, min_score=min_score)


def _bm25(store: Chroma, top_k: int, min_score: float) -> BM25Retriever:
    """Keyword retriever whose corpus is exactly the chunks stored in Chroma."""
    return BM25Retriever(BM25Index(load_documents_from_store(store)), top_k=top_k, min_score=min_score)


def _base_retriever(
    mode: RetrievalMode, store: Chroma, top_k: int, vector_min_score: float,
    bm25_min_score: float, candidate_k: int, rrf_k: int, vector_weight: float, bm25_weight: float,
) -> Retriever:
    """The first-stage retriever (vector, bm25 or hybrid), before any reranking."""
    if mode == "vector":
        return _vector(store, top_k, vector_min_score)
    if mode == "bm25":
        return _bm25(store, top_k, bm25_min_score)
    if mode == "hybrid":
        depth = max(candidate_k, top_k)              # each side must fetch at least top_k
        return HybridRetriever(
            retrievers={
                "vector": _vector(store, depth, vector_min_score),
                "bm25": _bm25(store, depth, bm25_min_score),
            },
            top_k=top_k,
            candidate_k=depth,
            rrf_k=rrf_k,
            weights={"vector": vector_weight, "bm25": bm25_weight},
        )
    raise ValueError(f"unknown retrieval mode: {mode!r}")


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
    scorer: Scorer | None = None,
    rerank_candidate_k: int = 10,
    rerank_min_score: float = 0.0,
    compress_scorer: Scorer | None = None,
    compress_max_sentences: int = 2,
    compress_min_score: float = 0.0,
    expander: QueryExpander | None = None,
    parent_store: ParentStore | None = None,   # section lookup; None turns the stage off (Step 16)
    parent_max_chars: int = 2000,
) -> Retriever:
    """Build a retriever: first stage, optional expansion, optional reranking, optional parent swap, optional compression."""
    # With reranking, the first stage returns MORE candidates (rerank_candidate_k).
    first_stage_k = max(rerank_candidate_k, top_k) if scorer else top_k
    retriever: Retriever = _base_retriever(mode, store, first_stage_k, vector_min_score, bm25_min_score,
                                           candidate_k, rrf_k, vector_weight, bm25_weight)

    # Stage 1b (optional): search every rewrite of the question, then fuse the rankings.
    if expander is not None:
        retriever = ExpandingRetriever(retriever, expander, top_k=first_stage_k,
                                       candidate_k=first_stage_k, rrf_k=rrf_k)

    # Stage 2 (optional): cross-encoder reranking of the CHILD chunks, cut to the final top_k.
    if scorer is not None:
        retriever = RerankingRetriever(retriever, scorer, top_k=top_k,
                                       candidate_k=first_stage_k, min_score=rerank_min_score)

    # Stage 2b (optional): replace each ranked child with its parent section, dropping duplicates (Step 16).
    if parent_store is not None:
        retriever = ParentChildRetriever(retriever, parent_store, top_k=top_k,
                                         max_parent_chars=parent_max_chars)

    # Stage 3 (optional): shorten the final chunks to their most relevant sentences.
    if compress_scorer is not None:
        retriever = CompressingRetriever(retriever, compress_scorer,
                                         max_sentences=compress_max_sentences,
                                         min_score=compress_min_score)
    return retriever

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
        scorer=get_scorer() if s.rerank_enabled else None,   # loads the cross-encoder once
        rerank_candidate_k=s.rerank_candidate_k,
        rerank_min_score=s.rerank_min_score,
        compress_scorer=get_scorer() if s.compression_enabled else None,   # same cached model
        compress_max_sentences=s.compression_max_sentences,
        compress_min_score=s.compression_min_score,
        expander=build_expander(                                   # None when expansion is off
            s.query_expansion,
            get_llm() if s.query_expansion != "none" else None,    # only load the LLM client when needed
            s.query_expansion_count,
        ),
        parent_store=ParentStore.from_dir(s.docs_dir) if s.parent_child_enabled else None,   # None when off
        parent_max_chars=s.parent_max_chars,
    )