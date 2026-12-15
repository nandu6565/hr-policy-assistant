"""Tests for CrossEncoderScorer (with a fake model - no download)."""
from app.retrieval import CrossEncoderScorer   # class under test


class FakeCrossEncoder:
    """Mimics CrossEncoder.predict(): records the pairs and returns preset scores."""

    def __init__(self, outputs: list[float]):
        self.outputs = outputs
        self.calls: list[dict] = []

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        self.calls.append({"pairs": list(pairs), "batch_size": batch_size,
                           "show_progress_bar": show_progress_bar})
        return self.outputs


def test_pairs_question_with_each_text():
    model = FakeCrossEncoder([0.9, 0.1])
    CrossEncoderScorer(model).score("sick days?", ["Sick Leave text", "Hotel text"])
    assert model.calls[0]["pairs"] == [("sick days?", "Sick Leave text"), ("sick days?", "Hotel text")]


def test_returns_plain_floats_in_order():
    scores = CrossEncoderScorer(FakeCrossEncoder([0.9, 0.1])).score("q", ["a", "b"])
    assert scores == [0.9, 0.1]
    assert all(type(s) is float for s in scores)


def test_batch_size_and_no_progress_bar():
    model = FakeCrossEncoder([0.5])
    CrossEncoderScorer(model, batch_size=8).score("q", ["a"])
    assert model.calls[0]["batch_size"] == 8
    assert model.calls[0]["show_progress_bar"] is False


def test_empty_texts_skip_the_model():
    model = FakeCrossEncoder([])
    assert CrossEncoderScorer(model).score("q", []) == []
    assert model.calls == []