"""Embeddings package: turn text into vectors that capture meaning."""
from app.embeddings.encoder import embed_chunks, embed_query
from app.embeddings.model import get_embeddings
from app.embeddings.similarity import cosine_similarity, rank_by_similarity

__all__ = [
    "get_embeddings", "embed_chunks", "embed_query",
    "cosine_similarity", "rank_by_similarity",
]