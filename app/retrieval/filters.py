"""Build ChromaDB metadata filters ("where" clauses)."""
from typing import Any


def build_source_filter(sources: list[str] | None) -> dict[str, Any] | None:
    """Restrict search to the given source files.

    None / []           -> None                          (search everything)
    ["a.md"]            -> {"source": "a.md"}            (exact match)
    ["a.md", "b.md"]    -> {"source": {"$in": [...]}}    (any of these)
    """
    if not sources:
        return None

    # Remove blanks and duplicates while keeping the caller's order.
    cleaned = list(dict.fromkeys(s.strip() for s in sources if s and s.strip()))
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"source": cleaned[0]}
    return {"source": {"$in": cleaned}}