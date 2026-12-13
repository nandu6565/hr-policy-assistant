"""Choose how many retrieved chunks fit into the prompt."""
from app.retrieval import RetrievedChunk   # input/output type; we measure len(chunk.text) for the budget


def select_within_budget(chunks: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """Keep the best-ranked chunks whose combined text fits within max_chars.

    - Order is preserved (chunks arrive best-first from the retriever).
    - The first chunk is always kept, even if it alone exceeds the budget,
      so a relevant answer is never dropped just because one chunk is long.
    """
    # Reject nonsense configuration early (e.g. MAX_CONTEXT_CHARS=0 in .env).
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")

    selected: list[RetrievedChunk] = []   # chunks that will go into the prompt
    used = 0                              # characters used so far

    for chunk in chunks:
        size = len(chunk.text)
        # `selected and ...` -> never stop before taking the first (most relevant) chunk.
        if selected and used + size > max_chars:
            # Stop (don't skip): skipping a long #2 to fit #3 would send a LESS relevant chunk.
            break
        selected.append(chunk)
        used += size

    return selected