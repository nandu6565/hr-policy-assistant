"""Ingestion package: turn policy files into retrievable chunks.

Other modules import from here, never from the internal files:
    from app.ingestion import load_and_split
"""
from app.ingestion.loader import load_documents
from app.ingestion.pipeline import load_and_split
from app.ingestion.splitter import split_documents

__all__ = ["load_documents", "split_documents", "load_and_split"]