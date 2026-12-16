"""Fuse ranked results from several queries into one list (Reciprocal Rank Fusion over queries)."""
from dataclasses import replace   # copy a frozen RetrievedChunk with a new score

from app.retrieval.schemas import RetrievedChunk   # result type

# Same damping constant as hybrid search (Step 10). 60 is the standard value from the RRF paper.
DEFAULT_QUERY_RRF_K = 60


def fuse_query_results(
    result_lists: list[list[RetrievedChunk]],
    k: int,
    rrf_k: int = DEFAULT_QUERY_RRF_K,
) -> list[RetrievedChunk]:
    """Merge one ranked list per query. A chunk found by several queries scores higher than one found once."""
    if k < 1:
        raise ValueError("k must be >= 1")

    scores: dict[str, float] = {}          # chunk_id -> accumulated RRF score
    first_seen: dict[str, RetrievedChunk] = {}   # chunk_id -> one copy of the chunk to return

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):   # ranks start at 1, as in RRF
            # Each list adds 1 / (rrf_k + rank): top ranks count more, and agreement across lists adds up.
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)   # keep the first copy; setdefault never overwrites

    # Best score first; ties broken by chunk_id so the order is deterministic.
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
    # replace() swaps in the fused score and keeps every other field, including the citation metadata.
    return [replace(first_seen[cid], score=round(scores[cid], 6)) for cid in ordered]