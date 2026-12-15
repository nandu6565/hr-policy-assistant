"""Tests for CompressingRetriever (fake base retriever + fake scorer, no models)."""
import pytest   # raises() and parametrize

from app.retrieval import CompressingRetriever, RetrievedChunk   # class under test + result type
from tests.rag.conftest import FakeRetriever                     # first-stage double (records calls)
from tests.retrieval.conftest import FakeScorer                  # scorer double (preset scores)


def chunk(cid: str, text: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=text, source="leave_policy.md", title="Leave",
                          section="Sick Leave", score=score, found_by=("vector", "bm25"))


# One chunk with three sentences, scored A < C < B.
TEXT = "Alpha rule. Beta rule. Gamma rule."
SCORES = {"Alpha rule.": 0.10, "Beta rule.": 0.90, "Gamma rule.": 0.50}


def make(chunks, max_sentences=2, min_score=0.0, scores=SCORES):
    base, scorer = FakeRetriever(list(chunks)), FakeScorer(scores)
    return CompressingRetriever(base, scorer, max_sentences=max_sentences, min_score=min_score), base, scorer


def test_keeps_best_sentences_in_original_order():
    retriever, _, _ = make([chunk("c1", TEXT)], max_sentences=2)
    # Best two are Beta (0.9) and Gamma (0.5); they are re-joined in the ORIGINAL order.
    assert retriever.retrieve("sick days?")[0].text == "Beta rule. Gamma rule."


def test_min_score_drops_weak_sentences():
    retriever, _, _ = make([chunk("c1", TEXT)], max_sentences=3, min_score=0.4)
    assert retriever.retrieve("sick days?")[0].text == "Beta rule. Gamma rule."


def test_chunk_dropped_when_no_sentence_passes():
    retriever, _, _ = make([chunk("c1", TEXT)], max_sentences=2, min_score=0.95)
    assert retriever.retrieve("sick days?") == []


def test_one_scorer_call_for_all_chunks():
    retriever, _, scorer = make([chunk("c1", TEXT), chunk("c2", "Delta rule.")])
    retriever.retrieve("sick days?")
    assert len(scorer.calls) == 1                       # batched: one model run, not one per chunk
    assert scorer.calls[0][1] == ["Alpha rule.", "Beta rule.", "Gamma rule.", "Delta rule."]


def test_metadata_and_score_preserved():
    retriever, _, _ = make([chunk("c1", TEXT, score=0.42)])
    top = retriever.retrieve("sick days?")[0]
    assert top.chunk_id == "c1"
    assert top.section == "Sick Leave"                  # citation still points to the section
    assert top.score == 0.42                            # first-stage score untouched
    assert top.found_by == ("vector", "bm25")           # provenance kept


def test_text_is_shorter_than_original():
    retriever, _, _ = make([chunk("c1", TEXT)], max_sentences=1)
    assert len(retriever.retrieve("sick days?")[0].text) < len(TEXT)


def test_no_chunks_means_scorer_not_called():
    retriever, _, scorer = make([])
    assert retriever.retrieve("cricket?") == []
    assert scorer.calls == []


def test_blank_query_rejected():
    retriever, _, _ = make([chunk("c1", TEXT)])
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.parametrize("kwargs", [{"max_sentences": 0}, {"min_score": 2.0}])
def test_invalid_config_rejected(kwargs):
    params = {"base": FakeRetriever([]), "scorer": FakeScorer(), **kwargs}
    with pytest.raises(ValueError):
        CompressingRetriever(**params)