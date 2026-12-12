"""Build the app's retriever from settings (the single place that chooses the strategy)."""
from functools import lru_cache

from app.core import get_settings
from app.retrieval.base import Retriever
from app.retrieval.vector import VectorRetriever
from app.vectorstore import get_vector_store


@lru_cache
def get_retriever() -> Retriever:
    """Configured retriever, cached for the life of the process.

    Step 10 will change THIS function to return a HybridRetriever;
    nothing else in the app needs to change.
    """
    settings = get_settings()
    return VectorRetriever(
        store=get_vector_store(),
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )