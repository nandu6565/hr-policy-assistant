"""Retrieval package: find the chunks most relevant to a question."""
from __future__ import annotations                 # allow the type-only imports below to be written as plain names

import importlib                                   # load a submodule by its dotted name, only when a name is first used
from typing import TYPE_CHECKING, Any              # TYPE_CHECKING is False at runtime; Any types the lazy loader

if TYPE_CHECKING:
    # Type checkers read these real imports. At runtime they don't run, so importing app.retrieval
    # no longer loads ChromaDB or the BM25 index for code that only needs one submodule.
    from app.retrieval.base import Retriever                                   # the common interface
    from app.retrieval.bm25 import BM25Index, BM25Retriever, tokenize          # keyword retrieval (Step 9)
    from app.retrieval.factory import create_retriever, get_retriever          # build by mode / cached app retriever
    from app.retrieval.filters import build_source_filter, normalize_sources   # source filtering helpers
    from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion   # hybrid retrieval (Step 10)
    from app.retrieval.schemas import RetrievedChunk                           # result type for every retriever
    from app.retrieval.vector import VectorRetriever                           # semantic retrieval (Step 7)
    from app.retrieval.rerank import (                                         # reranking (Step 11)
        CrossEncoderScorer,               # real scorer: wraps a sentence-transformers CrossEncoder
        RerankingRetriever,               # wraps any retriever and re-orders its candidates
        Scorer,                           # protocol: (query, texts) -> relevance scores
        get_scorer,                       # cached app scorer built from settings
    )
    from app.retrieval.compress import CompressingRetriever                    # shortens chunks to relevant sentences (Step 12)
    from app.retrieval.expand import ExpandingRetriever                        # searches several rewrites and fuses rankings (Step 15)
    from app.retrieval.parent import ParentChildRetriever, ParentStore         # child-to-section swap (Step 16)

# Maps each public name to the submodule that defines it.
_EXPORTS: dict[str, str] = {
    "Retriever": "app.retrieval.base",
    "BM25Index": "app.retrieval.bm25",
    "BM25Retriever": "app.retrieval.bm25",
    "tokenize": "app.retrieval.bm25",
    "create_retriever": "app.retrieval.factory",
    "get_retriever": "app.retrieval.factory",
    "build_source_filter": "app.retrieval.filters",
    "normalize_sources": "app.retrieval.filters",
    "HybridRetriever": "app.retrieval.hybrid",
    "reciprocal_rank_fusion": "app.retrieval.hybrid",
    "RetrievedChunk": "app.retrieval.schemas",
    "VectorRetriever": "app.retrieval.vector",
    "RerankingRetriever": "app.retrieval.rerank",
    "Scorer": "app.retrieval.rerank",
    "CrossEncoderScorer": "app.retrieval.rerank",
    "get_scorer": "app.retrieval.rerank",
    "CompressingRetriever": "app.retrieval.compress",
    "ExpandingRetriever": "app.retrieval.expand",
    "ParentChildRetriever": "app.retrieval.parent",
    "ParentStore": "app.retrieval.parent",
}

__all__ = [
    "Retriever", "RetrievedChunk",
    "VectorRetriever", "BM25Retriever", "BM25Index", "tokenize",
    "HybridRetriever", "reciprocal_rank_fusion",
    "create_retriever", "get_retriever",
    "build_source_filter", "normalize_sources",
    "RerankingRetriever", "Scorer", "CrossEncoderScorer", "get_scorer",
    "CompressingRetriever", "ExpandingRetriever",
    "ParentChildRetriever", "ParentStore",
]


def __getattr__(name: str) -> Any:
    """Called only when a name is not yet defined here: import its submodule and cache the result."""
    module_name = _EXPORTS.get(name)                    # look up which submodule defines this name
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")   # same error Python raises normally
    module = importlib.import_module(module_name)       # import the defining submodule now
    value = getattr(module, name)                       # fetch the name from that submodule
    globals()[name] = value                             # cache it so later lookups skip this function
    return value


def __dir__() -> list[str]:
    """Make tab-completion and dir() show the lazily loaded names too."""
    return sorted(set(globals()) | set(_EXPORTS))