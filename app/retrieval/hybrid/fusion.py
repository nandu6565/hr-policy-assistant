"""Reciprocal Rank Fusion: merge several ranked lists using positions, not raw scores."""
from dataclasses import replace   # copy a frozen dataclass with some fields changed

from app.retrieval.schemas import RetrievedChunk   # input and output item type

DEFAULT_RRF_K = 60   # smoothing constant from the original RRF paper (Cormack et al., 2009)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    weights: dict[str, float] | None = None,
    k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Fuse ranked lists into one list, best first.

    ranked_lists: {"vector": [...best first...], "bm25": [...best first...]}
    weights:      optional vote weight per list (default 1.0 each)
    k:            larger k -> rank differences matter less

    score(chunk) = sum over lists containing it of  weight / (k + rank)   (rank starts at 1)
    """
    if k < 1:
        raise ValueError("k must be >= 1")

    scores: dict[str, float] = {}                 # chunk_id -> accumulated RRF score
    first_seen: dict[str, RetrievedChunk] = {}    # chunk_id -> chunk object (text, metadata)
    found_by: dict[str, list[str]] = {}           # chunk_id -> names of lists that contained it

    for name, chunks in ranked_lists.items():
        weight = 1.0 if weights is None else weights.get(name, 1.0)
        for rank, chunk in enumerate(chunks, start=1):          # rank 1 = best
            cid = chunk.chunk_id
            # Each list "votes" for the chunk; better rank -> bigger vote.
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            # Keep the first object we saw (text/metadata are identical across lists).
            first_seen.setdefault(cid, chunk)
            found_by.setdefault(cid, []).append(name)

    # Highest score first; ties broken by chunk_id so results are deterministic.
    ordered_ids = sorted(scores, key=lambda cid: (-scores[cid], cid))

    # Return copies carrying the fused score and which lists found them.
    return [
        replace(first_seen[cid], score=round(scores[cid], 6), found_by=tuple(found_by[cid]))
        for cid in ordered_ids
    ]