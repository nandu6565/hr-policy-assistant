"""Source-file filters shared by all retrievers."""
from typing import Any   # value type of Chroma's "where" dict (strings, lists, nested dicts)


def normalize_sources(sources: list[str] | None) -> list[str]:
    """Clean a list of source file names: trim, drop blanks, remove duplicates, keep order.

    None / [] / ["", "  "]   -> []
    ["a.md", " b.md ", "a.md"] -> ["a.md", "b.md"]
    """
    if not sources:
        return []
    # dict.fromkeys removes duplicates while keeping first-seen order.
    return list(dict.fromkeys(s.strip() for s in sources if s and s.strip()))


def build_source_filter(sources: list[str] | None) -> dict[str, Any] | None:
    """Chroma "where" clause restricting search to the given source files (vector search).

    []                -> None                         (search everything)
    ["a.md"]          -> {"source": "a.md"}           (exact match)
    ["a.md", "b.md"]  -> {"source": {"$in": [...]}}   (any of these)
    """
    cleaned = normalize_sources(sources)
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"source": cleaned[0]}
    return {"source": {"$in": cleaned}}