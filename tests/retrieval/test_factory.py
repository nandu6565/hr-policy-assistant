"""Tests for create_retriever (mode selection)."""
import pytest   # raises()

from app.retrieval import (
    BM25Retriever,        # expected type for "bm25"
    HybridRetriever,      # expected type for "hybrid"
    VectorRetriever,      # expected type for "vector"
    create_retriever,     # factory under test
)
from app.retrieval import RerankingRetriever     # expected wrapper type when a scorer is given
from tests.retrieval.conftest import FakeScorer  # scorer double (no model download)
from app.retrieval import CompressingRetriever   # expected wrapper type when a compressor is given
from app.retrieval import ExpandingRetriever   # expected wrapper when an expander is given
from app.retrieval.parent import Parent, ParentChildRetriever, ParentStore   # Step 16 stage and inputs


def test_vector_mode_builds_vector_retriever(store):
    assert isinstance(create_retriever("vector", store), VectorRetriever)


def test_bm25_mode_builds_index_from_chroma(store):
    retriever = create_retriever("bm25", store)
    assert isinstance(retriever, BM25Retriever)
    assert len(retriever.index) == 4                     # all chunks in the temp store
    assert retriever.retrieve("password characters")[0].chunk_id == "it-000"


def test_hybrid_mode_combines_vector_and_bm25(store):
    # vector_min_score=-1 keeps every vector candidate (fake embeddings give arbitrary cosines).
    retriever = create_retriever("hybrid", store, vector_min_score=-1.0)
    assert isinstance(retriever, HybridRetriever)
    assert set(retriever.retrievers) == {"vector", "bm25"}
    top = retriever.retrieve("password characters")[0]
    assert top.chunk_id == "it-000"                      # BM25's only hit + a vector vote
    assert top.found_by == ("vector", "bm25")
    
def test_scorer_wraps_hybrid_with_reranker(store):
    scorer = FakeScorer()
    retriever = create_retriever("hybrid", store, top_k=2, vector_min_score=-1.0,
                                 scorer=scorer, rerank_candidate_k=4)
    assert isinstance(retriever, RerankingRetriever)
    assert isinstance(retriever.base, HybridRetriever)
    results = retriever.retrieve("password characters")
    assert len(results) == 2                             # cut to final top_k
    assert len(scorer.calls[0][1]) == 4                  # reranker saw all 4 candidates
    
def test_parent_swap_sits_inside_the_reranker_and_outside_the_compressor(store):
    parents = ParentStore([Parent(parent_id="p1", source="s.md", title="T",
                                  text="Employees receive 12 days of paid sick leave per year.")])
    retriever = create_retriever("hybrid", store, top_k=2, vector_min_score=-1.0,
                                 scorer=FakeScorer(), rerank_candidate_k=4,
                                 parent_store=parents)
    assert isinstance(retriever, ParentChildRetriever)     # the parent swap is the outermost stage here
    assert isinstance(retriever.base, RerankingRetriever)  # the reranker ranks children underneath it

def test_compressor_wraps_reranked_retriever(store):
    scorer = FakeScorer()
    retriever = create_retriever("hybrid", store, top_k=2, vector_min_score=-1.0,
                                 scorer=scorer, rerank_candidate_k=4,
                                 compress_scorer=scorer, compress_max_sentences=1)
    assert isinstance(retriever, CompressingRetriever)     # outermost wrapper
    assert isinstance(retriever.base, RerankingRetriever)  # reranker is inside it
    results = retriever.retrieve("password characters")
    assert len(results) <= 2                               # never more than top_k
    
class _NoExtraQueries:
    """Expander double that adds no rewrites (no LLM)."""

    def expand(self, question: str) -> list[str]:
        return []


def test_expander_sits_inside_the_reranker(store):
    scorer = FakeScorer()
    retriever = create_retriever("hybrid", store, top_k=2, vector_min_score=-1.0,
                                 scorer=scorer, rerank_candidate_k=4,
                                 expander=_NoExtraQueries())
    assert isinstance(retriever, RerankingRetriever)     # reranker is the outermost wrapper
    assert isinstance(retriever.base, ExpandingRetriever) # expansion sits directly inside it
    

def test_unknown_mode_rejected(store):
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        create_retriever("magic", store)                 # type: ignore[arg-type]