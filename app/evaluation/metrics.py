"""Ranking metrics at section level. Pure functions: no models, no files, no network."""
import math                                              # log2 for the nDCG position discount
from collections.abc import Iterable, Sequence           # input types for ranked lists and chunk streams

from app.retrieval.schemas import RetrievedChunk         # chunks carry the section name we score on


def _check_k(k: int) -> None:
    """Reject cut-offs that can't mean anything."""
    if k < 1:
        raise ValueError("k must be >= 1")


def _check_relevant(relevant: set[str]) -> None:
    """Scoring needs at least one correct section; out-of-scope questions are excluded before this point."""
    if not relevant:
        raise ValueError("relevant must not be empty; out-of-scope questions are excluded before scoring")


def distinct_sections(chunks: Iterable[RetrievedChunk]) -> list[str]:
    """Collapse chunks into the ordered list of distinct sections, best rank first."""
    seen: set[str] = set()                               # sections already listed
    ordered: list[str] = []                              # distinct sections in rank order
    for chunk in chunks:
        name = (chunk.section or "").strip().lower()     # normalise so "Sick Leave" and "sick leave" match
        if not name or name in seen:
            continue                                     # skip blanks and repeats; the first occurrence wins
        seen.add(name)
        ordered.append(name)
    return ordered


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the correct sections that appear in the top k."""
    _check_k(k)
    _check_relevant(relevant)
    found = len(set(ranked[:k]) & relevant)              # set intersection: a section counts once
    return found / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first correct section, or 0.0 if none is ranked."""
    _check_relevant(relevant)
    for position, section in enumerate(ranked, start=1):   # positions start at 1, as in the metric definition
        if section in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance: 1.0 means the best possible order."""
    _check_k(k)
    _check_relevant(relevant)
    # DCG: each correct section adds 1 / log2(rank + 1), so higher positions count more.
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, section in enumerate(ranked[:k], start=1)
        if section in relevant
    )
    # IDCG: the best DCG possible, with every correct section placed at the top.
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / idcg                                    # idcg > 0 because relevant is non-empty