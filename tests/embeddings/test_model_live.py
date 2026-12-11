"""Real-model tests. Opt in: $env:RUN_MODEL_TESTS="1" (downloads ~130 MB once)."""
import os

import numpy as np
import pytest
from langchain_core.documents import Document

from app.embeddings import embed_chunks, embed_query, get_embeddings, rank_by_similarity

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to load the real embedding model")


def test_dimension_and_normalisation():
    vector = embed_query("annual leave", get_embeddings())
    assert len(vector) == 384
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-3)


def test_semantic_match_beats_unrelated_text():
    chunks = [
        Document(page_content="## Sick Leave  Employees receive 12 days of paid sick leave."),
        Document(page_content="## Passwords  Passwords must be at least 12 characters."),
    ]
    model = get_embeddings()
    vectors = embed_chunks(chunks, model)
    best_index, _ = rank_by_similarity(embed_query("I'm unwell, how many days off?", model),
                                       vectors, top_k=1)[0]
    assert best_index == 0