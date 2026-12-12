"""Open the collection and wrap it as a LangChain vector store."""
import logging
from functools import lru_cache

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.core import get_settings
from app.embeddings import get_embeddings
from app.vectorstore.client import get_chroma_client

logger = logging.getLogger(__name__)

# Distance function used by the HNSW index. Our embeddings are normalised,
# so cosine distance = 1 - cosine similarity (0 = identical meaning).
DISTANCE_METRIC = "cosine"


def open_collection(client: ClientAPI, name: str, embedding_model: str) -> Collection:
    """Get or create the collection, recording which embedding model built it."""
    collection = client.get_or_create_collection(
        name=name,
        # Only applied when the collection is CREATED; ignored if it already exists.
        metadata={"hnsw:space": DISTANCE_METRIC, "embedding_model": embedding_model},
    )
    _check_embedding_model(collection, embedding_model)
    return collection


def build_vector_store(
    client: ClientAPI, collection_name: str, embeddings: Embeddings, embedding_model: str
) -> Chroma:
    """Create the LangChain Chroma wrapper on top of a (verified) collection."""
    # Create/verify the collection first so the model check always runs.
    open_collection(client, collection_name, embedding_model)
    return Chroma(
        client=client,                       # reuse our configured client
        collection_name=collection_name,     # attaches to the collection opened above
        embedding_function=embeddings,       # used for both indexing and queries
    )


@lru_cache
def get_vector_store() -> Chroma:
    """App-wide vector store built from settings (cached: one per process)."""
    settings = get_settings()
    return build_vector_store(
        client=get_chroma_client(),
        collection_name=settings.chroma_collection,
        embeddings=get_embeddings(),
        embedding_model=settings.embedding_model,
    )


def reset_collection(client: ClientAPI, name: str) -> None:
    """Delete a collection entirely (used before a full rebuild)."""
    try:
        client.delete_collection(name)
        logger.warning("Deleted collection '%s'", name)
    except Exception as exc:  # Chroma raises different error types across versions
        logger.info("Collection '%s' did not exist, nothing to reset (%s)", name, exc)


def _check_embedding_model(collection: Collection, expected: str) -> None:
    """Refuse to use a collection built with a different embedding model."""
    stored = (collection.metadata or {}).get("embedding_model")
    if stored and stored != expected:
        # Vectors from different models live in different "spaces":
        # searching them with the new model returns garbage, silently.
        raise RuntimeError(
            f"Collection '{collection.name}' was built with '{stored}' but "
            f"EMBEDDING_MODEL is '{expected}'. Rebuild it: python -m app.vectorstore --reset"
        )