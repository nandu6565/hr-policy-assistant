"""Split Documents into retrievable chunks with Chroma-safe metadata and stable IDs."""
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)

# Markdown heading -> metadata key
HEADERS = [("#", "title"), ("##", "section")]
# Gentlest split first: paragraph > line > sentence > word > character
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_documents(
    documents: list[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> list[Document]:
    """Split by Markdown headings, then by size; attach metadata and stable IDs."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    header_splitter = _build_header_splitter()
    size_splitter = _build_size_splitter(chunk_size, chunk_overlap)

    chunks: list[Document] = []
    for doc in documents:
        source = doc.metadata["source"]
        sections = header_splitter.split_text(doc.page_content)
        _normalize_metadata(sections, source)
        pieces = size_splitter.split_documents(sections)
        _assign_chunk_ids(pieces, source)
        chunks.extend(pieces)

    logger.info("Split %d documents into %d chunks (size=%d, overlap=%d)",
                len(documents), len(chunks), chunk_size, chunk_overlap)
    return chunks


def _build_header_splitter() -> MarkdownHeaderTextSplitter:
    # strip_headers=False keeps "## Sick Leave" in the text, which improves retrieval
    return MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)


def _build_size_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
    )


def _normalize_metadata(sections: list[Document], source: str) -> None:
    """Give every section the same keys; never None (ChromaDB rejects None values)."""
    stem = Path(source).stem
    for section in sections:
        section.metadata = {
            "source": source,
            "title": section.metadata.get("title", stem),
            "section": section.metadata.get("section", ""),
        }


def _assign_chunk_ids(chunks: list[Document], source: str) -> None:
    """Stable, readable IDs (e.g. leave_policy-002) so re-ingestion upserts, not duplicates."""
    stem = Path(source).stem
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{stem}-{index:03d}"