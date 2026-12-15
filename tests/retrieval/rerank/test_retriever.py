"""Tests for RerankingRetriever (fake first-stage retriever + fake scorer)."""
import pytest   # raises(), parametrize

from app.retrieval import RerankingRetriever, RetrievedChunk   # class under test + result type
from tests.rag.conftest import FakeRetriever                   # first-stage double (records calls)
from tests.retrieval.conftest import FakeScorer                # scorer double (preset scores)


def chunk(cid: str, score: float = 0.03) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=f"text {cid}", source="s.md", title="T",
                          section=cid, score=score, found_by=("vector", "bm25"))


# First stage (e.g. hybrid) order: claims, sick, casual
CANDIDATES = [chunk("claims"), chunk("sick"), chunk("casual")]
# Reranker opinion: sick most relevant, casual next, claims irrelevant
SCORES = {"text sick": 0.95, "text casual": 0.60, "text claims": 0.02}


def make(top_k: int = 2, min_score: float = 0.0, candidates=CANDIDATES):
    base, scorer = FakeRetriever(list(candidates)), FakeScorer(SCORES)
    return RerankingRetriever(base, scorer, top_k=top_k, candidate_k=10, min_score=min_score), base, scorer


def test_reorders_by_reranker_score():
    retriever, _, _ = make(top_k=3)
    assert [c.chunk_id for c in retriever.retrieve("unwell?")] == ["sick", "casual", "claims"]


def test_score_replaced_and_found_by_kept():
    retriever, _, _ = make()
    top = retriever.retrieve("unwell?")[0]
    assert top.score == 0.95                      # reranker relevance, not the 0.03 RRF score
    assert top.found_by == ("vector", "bm25")     # first-stage provenance preserved


def test_cut_to_top_k():
    retriever, _, _ = make(top_k=2)
    assert len(retriever.retrieve("unwell?")) == 2


def test_threshold_drops_irrelevant_chunks():
    retriever, _, _ = make(top_k=3, min_score=0.1)
    assert [c.chunk_id for c in retriever.retrieve("unwell?")] == ["sick", "casual"]


def test_asks_base_for_candidate_depth_with_sources():
    retriever, base, _ = make()
    retriever.retrieve("  unwell?  ", sources=["leave_policy.md"])
    assert base.calls == [("unwell?", ["leave_policy.md"], 10)]


def test_no_candidates_means_model_not_called():
    retriever, _, scorer = make(candidates=[])
    assert retriever.retrieve("cricket?") == []
    assert scorer.calls == []                     # refusal path stays fast


def test_scorer_sees_question_and_texts():
    retriever, _, scorer = make()
    retriever.retrieve("unwell?")
    assert scorer.calls == [("unwell?", ["text claims", "text sick", "text casual"])]


def test_blank_query_rejected():
    retriever, _, _ = make()
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": 5, "candidate_k": 3},
                                    {"min_score": -0.1}, {"min_score": 1.5}])
def test_invalid_config_rejected(kwargs):
    params = {"base": FakeRetriever([]), "scorer": FakeScorer(), **kwargs}
    with pytest.raises(ValueError):
        RerankingRetriever(**params)