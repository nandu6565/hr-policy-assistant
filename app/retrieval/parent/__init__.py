"""Parent-child retrieval: match small chunks, answer from the whole section they belong to."""
from app.retrieval.parent.retriever import ParentChildRetriever   # the retriever wrapper
from app.retrieval.parent.store import Parent, ParentStore         # section record and its lookup

__all__ = ["Parent", "ParentChildRetriever", "ParentStore"]