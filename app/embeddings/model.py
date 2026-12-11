"""Load the embedding model once. The ONLY file that knows which model we use."""
import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.core import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_embeddings() -> Embeddings:
    """Return a cached sentence-transformers model (first call downloads ~130 MB)."""
    settings = get_settings()
    logger.info("Loading embedding model %s on %s",
                settings.embedding_model, settings.embedding_device)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={
            "normalize_embeddings": True,   # unit-length vectors -> cosine = dot product
            "batch_size": 32,               # texts encoded per forward pass
        },
    )