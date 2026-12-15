"""Contextual compression: keep only the sentences of each chunk that answer the question."""
from app.retrieval.compress.retriever import CompressingRetriever   # decorator for any retriever
from app.retrieval.compress.splitter import split_sentences         # chunk text -> sentences

__all__ = ["CompressingRetriever", "split_sentences"]