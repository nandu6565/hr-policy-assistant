"""Turn chunks and questions into vectors."""
import logging
import time

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.embeddings.model import get_embeddings

logger = logging.getLogger(__name__)


def embed_chunks(chunks: list[Document], embeddings: Embeddings | None = None) -> list[list[float]]:
    """Embed the text of each chunk. Returns one vector per chunk, same order."""
    if not chunks:
        return []
    model = embeddings or get_embeddings()

    start = time.perf_counter()
    vectors = model.embed_documents([chunk.page_content for chunk in chunks])
    logger.info("Embedded %d chunks in %.2fs (dim=%d)",
                len(vectors), time.perf_counter() - start, len(vectors[0]))
    return vectors


def embed_query(question: str, embeddings: Embeddings | None = None) -> list[float]:
    """Embed a single user question."""
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    model = embeddings or get_embeddings()
    return model.embed_query(question)