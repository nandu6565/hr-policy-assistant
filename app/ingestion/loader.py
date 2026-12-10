"""Load raw policy documents from disk."""
import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_PATTERN = "*.md"


def load_documents(docs_dir: Path) -> list[Document]:
    """Read every non-empty Markdown file in docs_dir into a Document."""
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs folder not found: {docs_dir}")

    documents = [doc for path in sorted(docs_dir.glob(SUPPORTED_PATTERN))
                 if (doc := _read_file(path)) is not None]

    if not documents:
        raise ValueError(f"No non-empty {SUPPORTED_PATTERN} files found in {docs_dir}")
    logger.info("Loaded %d documents from %s", len(documents), docs_dir)
    return documents


def _read_file(path: Path) -> Document | None:
    """Read one file; return None (with a warning) if it is empty."""
    text = path.read_text(encoding="utf-8").strip()      # utf-8: keeps ₹ intact on Windows
    if not text:
        logger.warning("Skipping empty file: %s", path.name)
        return None
    return Document(page_content=text, metadata={"source": path.name})