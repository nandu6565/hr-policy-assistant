"""Load the chunk corpus for BM25 from ChromaDB (single source of truth)."""
from langchain_chroma import Chroma             # the LangChain vector store wrapper from Step 6
from langchain_core.documents import Document   # what we rebuild from Chroma's raw records


def load_documents_from_store(store: Chroma) -> list[Document]:
    """Return every stored chunk as a Document, sorted by chunk_id.

    Reading from Chroma (instead of re-reading docs/) guarantees that BM25 and
    vector search see EXACTLY the same chunks with the same IDs - required for
    combining them in hybrid search (Step 10).
    """
    # Ask Chroma for texts + metadata only (embeddings are large and not needed).
    data = store.get(include=["documents", "metadatas"])

    documents: list[Document] = []
    for chunk_id, text, metadata in zip(data["ids"], data["documents"], data["metadatas"]):
        meta = dict(metadata or {})          # copy; metadata can be None for odd records
        meta.setdefault("chunk_id", chunk_id)   # guarantee the ID is in the metadata
        documents.append(Document(page_content=text or "", metadata=meta))

    # Chroma doesn't promise an order; sort so the index is identical on every run.
    documents.sort(key=lambda doc: str(doc.metadata["chunk_id"]))
    return documents