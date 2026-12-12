"""CLI: build or sync the vector index.

    python -m app.vectorstore            # sync index with docs/
    python -m app.vectorstore --reset    # delete and rebuild from scratch
"""
import argparse

from app.core import get_settings, setup_logging
from app.ingestion import load_and_split
from app.vectorstore import get_chroma_client, get_vector_store, index_chunks, reset_collection

SANITY_QUERY = "How many sick leaves do I get?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or sync the HR policy vector index.")
    parser.add_argument("--reset", action="store_true",
                        help="delete the collection first (needed after changing EMBEDDING_MODEL)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    # Reset BEFORE opening the store, so the cached store points at the fresh collection.
    if args.reset:
        reset_collection(get_chroma_client(), settings.chroma_collection)

    chunks = load_and_split()               # Step 4: docs -> chunks
    store = get_vector_store()              # Step 6: open (or create) the collection
    report = index_chunks(store, chunks)    # Step 6: upsert + delete stale

    print(f"\nCollection : {settings.chroma_collection}")
    print(f"Location   : {settings.chroma_dir}")
    print(f"Upserted   : {report.upserted}")
    print(f"Deleted    : {report.deleted}")
    print(f"Total      : {report.total}")
    print(f"Time       : {report.seconds}s")

    # Sanity check: the index answers a query (full retrieval logic comes in Step 7).
    print(f"\nSanity query: {SANITY_QUERY!r}")
    for doc, distance in store.similarity_search_with_score(SANITY_QUERY, k=3):
        print(f"   distance={distance:.3f}  {doc.metadata['chunk_id']:<26} ({doc.metadata['section']})")


if __name__ == "__main__":
    main()