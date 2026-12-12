"""Keep the vector store in sync with the current set of chunks."""
import logging
import time
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# How many chunks to embed + write per call (bounds memory and request size).
DEFAULT_BATCH_SIZE = 64


@dataclass(frozen=True)
class IndexReport:
    """Summary of one indexing run (returned so callers/tests can assert on it)."""
    upserted: int      # chunks added or updated this run
    deleted: int       # stale chunks removed (their source text no longer exists)
    total: int         # chunks in the collection after the run
    seconds: float     # wall-clock duration


def index_chunks(
    store: Chroma, chunks: list[Document], batch_size: int = DEFAULT_BATCH_SIZE
) -> IndexReport:
    """Upsert chunks by chunk_id and delete chunks that no longer exist.

    Idempotent: running it again with the same chunks changes nothing.
    """
    start = time.perf_counter()
    ids = _chunk_ids(chunks)

    # 1) Remove chunks that are in the DB but not in the new chunk set
    #    (e.g. a section was deleted from a policy file).
    stale_ids = sorted(_existing_ids(store) - set(ids))
    if stale_ids:
        store.delete(ids=stale_ids)
        logger.info("Deleted %d stale chunks", len(stale_ids))

    # 2) Upsert in batches: same ID -> overwrite, new ID -> insert.
    #    langchain-chroma uses Chroma's upsert under the hood, so no duplicates.
    for begin in range(0, len(chunks), batch_size):
        end = begin + batch_size
        store.add_documents(chunks[begin:end], ids=ids[begin:end])
        logger.debug("Upserted chunks %d-%d", begin, min(end, len(chunks)) - 1)

    report = IndexReport(
        upserted=len(chunks),
        deleted=len(stale_ids),
        total=len(_existing_ids(store)),
        seconds=round(time.perf_counter() - start, 2),
    )
    logger.info("Index sync done | %s", report)
    return report


def _chunk_ids(chunks: list[Document]) -> list[str]:
    """Read chunk_id from metadata and make sure every ID is unique."""
    try:
        ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    except KeyError as exc:
        raise ValueError("every chunk needs metadata['chunk_id'] (see app.ingestion)") from exc

    if len(ids) != len(set(ids)):
        # Duplicate IDs would make one chunk silently overwrite another.
        raise ValueError("duplicate chunk_id values found; IDs must be unique")
    return ids


def _existing_ids(store: Chroma) -> set[str]:
    """IDs currently stored in the collection."""
    # include=["metadatas"] keeps the response small: we only need the IDs
    # (documents and embeddings are not returned).
    return set(store.get(include=["metadatas"])["ids"])