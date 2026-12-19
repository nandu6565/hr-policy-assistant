"""Tests for the runner: aggregation, out-of-scope handling, de-duplication and depth (fake retriever, no models)."""
import pytest                                            # raises() for the bad-cut-off case

from app.evaluation.dataset import EvalCase              # labelled question type
from app.evaluation.runner import evaluate               # code under test
from app.retrieval.schemas import RetrievedChunk         # chunk type the fake returns


def chunk(cid: str, section: str) -> RetrievedChunk:
    """Build a chunk with the given section."""
    return RetrievedChunk(chunk_id=cid, text="t", source="s.md", title="T",
                          section=section, score=0.5, found_by=("hybrid",))


class FakeRetrieve:
    """Returns canned chunks per question and records the depth it was asked for."""

    def __init__(self, answers):
        self.answers = answers                           # question -> list of chunks
        self.depths: list[int] = []                      # every depth requested

    def __call__(self, question, depth):
        self.depths.append(depth)
        return list(self.answers.get(question, []))


def test_means_are_averaged_over_in_scope_questions():
    cases = [EvalCase("q1", ("sick leave",)), EvalCase("q2", ("hotels",))]
    answers = {
        "q1": [chunk("a", "Sick Leave")],                                   # correct at rank 1
        "q2": [chunk("b", "Sick Leave"), chunk("c", "Hotels")],             # correct at rank 2
    }
    report = evaluate(FakeRetrieve(answers), cases, ks=[1, 2])
    assert report.mean_recall(1) == pytest.approx(0.5)                     # q1 hit, q2 missed at k=1
    assert report.mean_reciprocal_rank() == pytest.approx(0.75)            # (1 + 0.5) / 2
    assert report.mean_ndcg(1) == pytest.approx(0.5)                       # (1 + 0) / 2


def test_out_of_scope_questions_are_counted_but_not_scored():
    cases = [EvalCase("q1", ("sick leave",)), EvalCase("cricket", ())]
    answers = {"q1": [chunk("a", "Sick Leave")], "cricket": [chunk("z", "Hotels")]}
    report = evaluate(FakeRetrieve(answers), cases, ks=[1])
    assert len(report.cases) == 1                                          # only the in-scope question is scored
    assert report.out_of_scope == 1
    assert report.out_of_scope_returned == 1                               # retrieval still returned something
    assert report.out_of_scope_hits == (("cricket", ("hotels",)),)         # the question and the section it matched


def test_repeated_sections_count_once_and_depth_is_the_largest_k():
    cases = [EvalCase("q", ("hotels",))]
    answers = {"q": [chunk("a", "Sick Leave"), chunk("b", "Sick Leave"), chunk("c", "Hotels")]}
    fake = FakeRetrieve(answers)
    report = evaluate(fake, cases, ks=[2])
    assert report.cases[0].ranked == ("sick leave", "hotels")              # the duplicate is gone
    assert report.cases[0].recall[2] == pytest.approx(1.0)
    assert report.cases[0].reciprocal_rank == pytest.approx(0.5)           # hotels is second after de-duplication
    assert fake.depths == [2]                                              # one call, at the largest k


@pytest.mark.parametrize("ks", [[], [0]])
def test_invalid_cut_offs_are_rejected(ks):
    with pytest.raises(ValueError):
        evaluate(FakeRetrieve({}), [], ks=ks)