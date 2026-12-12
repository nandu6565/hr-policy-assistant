"""Create the ChromaDB client: the connection to the on-disk database."""
import logging
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.api import ClientAPI

from app.core import get_settings

logger = logging.getLogger(__name__)

def create_chroma_client(persist_dir: Path) -> ClientAPI:
    """Open (or create) a persistent ChromaDB database in persist_dir."""
    # Make sure the folder exists; Chroma stores a SQLite file + index files here.
    persist_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Opening ChromaDB at %s", persist_dir)
    return chromadb.PersistentClient(
        path=str(persist_dir),
        # Chroma sends anonymous usage stats by default; turn that off.
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    
    
@lru_cache
def get_chroma_client() -> ClientAPI:
    """App-wide client, created once from settings and reused everywhere."""
    return create_chroma_client(get_settings().chroma_dir)