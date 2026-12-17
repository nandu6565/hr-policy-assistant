"""Tests for ParentChildRetriever with a fake child retriever and a real ParentStore (no models)."""
import pytest                                                     # raises() and parametrize

from app.retrieval import RetrievedChunk                          # result type
from app.retrieval.parent import Parent, ParentChildRetriever, ParentStore   # classes under test

# Two sections of one document. Children are sentences taken from inside them.
SICK_TEXT = "## Sick Leave\nEmployees receive 12 days of paid sick leave per year. Notes about eligibility."
CASUAL_TEXT = "## Casual Leave\nEmployees receive 12 days of casual leave for personal matters."
STORE = ParentStore([
    Parent(parent_id="leave.md#1", source="leave.md", title="Leave", text=SICK_TEXT),
    Parent(parent_id="leave.md#2", source="leave.md", title="Leave", text=CASUAL_TEXT),
])


def child(cid: str, text: str, score: float = 0.5) -> RetrievedChunk:
    """Build a child chunk with the given text and score."""
    return RetrievedChunk(chunk_id=cid, text=text, source="leave.md", title="Leave",
                          section="Sick Leave", score=score, found_by=("hybrid",))


class FixedRetriever:
    """Returns the same children every time, in the order given (already ranked)."""

    def __init__(self, children: list[RetrievedChunk]) -> None:
        self.children = children

    def retrieve(self, query, sources=None, top_k=None):
        return list(self.children)


def test_child_is_replaced_by_its_parent_section():
    base = FixedRetriever([child("c1", "Employees receive 12 days of paid sick leave per year.", 0.9)])
    results = ParentChildRetriever(base, STORE, top_k=2).retrieve("sick days?")
    assert len(results) == 1
    assert results[0].text == SICK_TEXT                  # the whole section, not the child
    assert results[0].chunk_id == "leave.md#1"           # the parent's id
    assert results[0].score == 0.9                       # the reranker's score is kept
    assert results[0].source == "leave.md"               # citation metadata is kept


def test_children_from_one_section_collapse_to_the_best_ranked():
    base = FixedRetriever([
        child("c1", "Employees receive 12 days of paid sick leave per year.", 0.9),   # rank 1
        # rank 2, same section; long enough (over 40 characters) for find() to match it
        child("c2", "12 days of paid sick leave per year. Notes about eligibility.", 0.4),
    ])
    results = ParentChildRetriever(base, STORE, top_k=3).retrieve("sick days?")
    assert [r.chunk_id for r in results] == ["leave.md#1"]   # one copy, at the better rank
    assert results[0].score == 0.9                            # the better-ranked child's score is kept


def test_rank_order_is_kept_across_sections():
    base = FixedRetriever([
        child("c2", "Employees receive 12 days of casual leave for personal matters.", 0.8),
        child("c1", "Employees receive 12 days of paid sick leave per year.", 0.6),
    ])
    results = ParentChildRetriever(base, STORE, top_k=2).retrieve("leave?")
    assert [r.chunk_id for r in results] == ["leave.md#2", "leave.md#1"]   # reranker's order preserved


def test_unmatched_child_is_kept_unchanged():
    orphan = child("c9", "Text that does not appear in any section of this policy at all.", 0.3)
    results = ParentChildRetriever(FixedRetriever([orphan]), STORE, top_k=2).retrieve("q")
    assert results[0].chunk_id == "c9"                   # no section found, so the child stays
    assert results[0].text == orphan.text


def test_long_parent_is_truncated_to_the_cap():
    long_text = "## Big\n" + "Employees receive leave under the policy. " * 60   # well over the cap
    store = ParentStore([Parent(parent_id="big#1", source="big.md", title="Big", text=long_text)])
    base = FixedRetriever([child("c1", "Employees receive leave under the policy. Employees receive leave under the policy.")])
    results = ParentChildRetriever(base, store, top_k=1, max_parent_chars=300).retrieve("leave?")
    assert len(results[0].text) <= 303                   # cap plus the three-character "..."
    assert results[0].text.endswith("...")


def test_blank_query_rejected():
    retriever = ParentChildRetriever(FixedRetriever([]), STORE, top_k=2)
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"max_parent_chars": 50}])
def test_invalid_config_rejected(kwargs):
    params = {"base": FixedRetriever([]), "store": STORE, **kwargs}
    with pytest.raises(ValueError):
        ParentChildRetriever(**params)