"""Vector store package: persist chunk embeddings in ChromaDB and keep them in sync."""
from app.vectorstore.client import create_chroma_client, get_chroma_client
from app.vectorstore.indexer import IndexReport, index_chunks
from app.vectorstore.store import (
    build_vector_store,
    get_vector_store,
    open_collection,
    reset_collection,
)

__all__ = [
    "create_chroma_client", "get_chroma_client",
    "open_collection", "build_vector_store", "get_vector_store", "reset_collection",
    "index_chunks", "IndexReport",
]