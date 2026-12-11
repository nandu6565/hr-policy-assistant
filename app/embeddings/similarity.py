"""Vector similarity helpers (ChromaDB does this internally from Step 6;
here we do it by hand to understand what 'semantic search' actually computes)."""
from collections.abc import Sequence

import numpy as np


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between two vectors: 1 = same meaning, 0 = unrelated."""
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if va.shape != vb.shape:
        raise ValueError(f"dimension mismatch: {va.shape} vs {vb.shape}")
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        raise ValueError("cannot compare a zero vector")
    return float(va @ vb / denom)


def rank_by_similarity(
    query: Sequence[float], candidates: Sequence[Sequence[float]], top_k: int = 3
) -> list[tuple[int, float]]:
    """Return (index, score) of the top_k most similar candidates, best first."""
    scores = [(i, cosine_similarity(query, c)) for i, c in enumerate(candidates)]
    return sorted(scores, key=lambda pair: pair[1], reverse=True)[:top_k]