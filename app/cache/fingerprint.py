"""Build the fingerprint of the settings that change what the RAG pipeline answers."""

# Settings: typed configuration from Step 1. Read here for the fields that affect answers.
from app.core.config import Settings
# config_fingerprint: turns a dict of settings into a stable string.
from app.cache.keys import config_fingerprint


def settings_fingerprint(settings: Settings, index_version: str) -> str:
    """Return the fingerprint for the current configuration and index contents."""
    return config_fingerprint(
        {
            "model": settings.groq_model,                  # the generator changes the wording
            "embedding": settings.embedding_model,         # a different embedder returns different chunks
            "collection": settings.chroma_collection,      # a different index holds different text
            "index": index_version,                        # changes when the documents are re-indexed
            "retrieval": settings.retrieval_mode,          # vector, bm25 or hybrid
            "top_k": settings.retrieval_top_k,             # how many chunks can reach the prompt
            "min_score": settings.retrieval_min_score,     # the refusal threshold
            "rerank": settings.rerank_enabled,             # changes which chunks survive
            "compress": settings.compression_enabled,      # changes the context text
            "parent": settings.parent_child_enabled,       # changes the context text
            "context_chars": settings.max_context_chars,   # the prompt budget
        }
    )