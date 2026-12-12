"""Retrieval package: find the chunks most relevant to a question."""
from app.retrieval.base import Retriever
from app.retrieval.factory import get_retriever
from app.retrieval.filters import build_source_filter
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.vector import VectorRetriever

__all__ = ["Retriever", "RetrievedChunk", "VectorRetriever", "get_retriever",
           "build_source_filter"]