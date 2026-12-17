"""ParentChildRetriever: replaces each ranked child chunk with its parent section and removes duplicates."""
import logging                              # log how many children became parents
from dataclasses import replace             # copy a frozen RetrievedChunk with new text and id

from app.retrieval.base import Retriever                    # the wrapped retriever (the reranker)
from app.retrieval.parent.store import ParentStore           # finds the section for a child
from app.retrieval.schemas import RetrievedChunk             # result type

logger = logging.getLogger(__name__)   # logger named "app.retrieval.parent.retriever"

MIN_PARENT_CHARS = 200                 # below this the cap would cut sections to near nothing


def _truncate(text: str, limit: int) -> str:
    """Cap text at about `limit` characters, cutting at a word boundary where possible."""
    if len(text) <= limit:
        return text                     # short enough: return unchanged
    cut = text[:limit]                  # hard cut first
    space = cut.rfind(" ")              # the last space inside the limit
    if space > limit // 2:              # only back off to a word boundary if it isn't too far back
        cut = cut[:space]
    return cut.rstrip() + "..."         # plain ASCII ellipsis, safe on Windows consoles


class ParentChildRetriever:
    """Decorator: keeps the wrapped retriever's ranking, but answers from each child's whole section."""

    def __init__(
        self,
        base: Retriever,
        store: ParentStore,
        top_k: int = 4,
        max_parent_chars: int = 2000,
    ) -> None:
        # ---- validate configuration once ----
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if max_parent_chars < MIN_PARENT_CHARS:
            raise ValueError(f"max_parent_chars must be >= {MIN_PARENT_CHARS}")
        self.base = base                       # the reranked child retriever
        self.store = store                     # child -> section lookup
        self.top_k = top_k                     # results returned
        self.max_parent_chars = max_parent_chars   # cap on each parent's text

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rank children as usual, then return the best parent for each distinct section."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        k = top_k or self.top_k

        children = self.base.retrieve(query, sources=sources, top_k=k)   # already in rank order

        seen: set[str] = set()                 # ids of parents already returned
        results: list[RetrievedChunk] = []
        swapped = 0                            # how many children were replaced by a parent

        for child in children:
            parent = self.store.find(child.text)   # which section holds this child?
            if parent is None:
                key = child.chunk_id                # no section found: keep the child as it is
                text = child.text
            else:
                key = parent.parent_id              # the section's id is the de-duplication key
                text = _truncate(parent.text, self.max_parent_chars)
                swapped += 1
            if key in seen:
                continue                            # this section is already in the results at a better rank
            seen.add(key)
            # replace() keeps score, source, title, section and found_by; only the id and text change.
            results.append(replace(child, chunk_id=key, text=text))

        logger.info("ParentChild | children=%d parents_swapped=%d results=%d",
                    len(children), swapped, len(results))
        return results