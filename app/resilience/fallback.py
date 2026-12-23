"""Fallback answer when the LLM is unavailable: return the best retrieved policy text instead of an error."""
from collections.abc import Sequence  # read-only sequence of retrieved chunks
from app.retrieval.schemas import RetrievedChunk  # chunk type with text and citation

DEGRADED_PREFIX = "The assistant is temporarily unavailable. The closest policy text is:"  # labels the reply as not generated
NO_CONTEXT_MESSAGE = "The assistant is temporarily unavailable, and no matching policy text was found. Please try again shortly."


def extractive_fallback(chunks: Sequence[RetrievedChunk], max_chars: int = 600) -> str:
    """Return the top retrieved passage with its citation, or a plain message if nothing was retrieved."""
    if not chunks:  # retrieval found nothing to show
        return NO_CONTEXT_MESSAGE
    best = chunks[0]  # assumes the retriever returns chunks ranked best first
    text = best.text.strip()  # the passage without surrounding whitespace
    if len(text) > max_chars:  # keep the reply short; the citation points to the full section
        text = text[:max_chars].rstrip() + "..."
    return f"{DEGRADED_PREFIX}\n\n{text}\n\nSource: {best.citation}"  # label, passage, then where it came from