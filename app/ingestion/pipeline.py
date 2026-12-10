"""Ingestion pipeline: the one call later steps use (settings -> load -> split)."""
from pathlib import Path

from langchain_core.documents import Document

from app.core import get_settings
from app.ingestion.loader import load_documents
from app.ingestion.splitter import split_documents


def load_and_split(docs_dir: Path | None = None) -> list[Document]:
    """Load all policy docs and return chunks using configured sizes."""
    settings = get_settings()
    documents = load_documents(docs_dir or settings.docs_dir)
    return split_documents(documents, settings.chunk_size, settings.chunk_overlap)