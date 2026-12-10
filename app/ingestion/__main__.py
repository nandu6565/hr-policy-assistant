"""CLI: python -m app.ingestion  -> print a chunking report."""
from collections import Counter

from app.core import get_settings, setup_logging
from app.ingestion import load_and_split
from app.core.logging_config import setup_logging


def main() -> None:
    setup_logging(get_settings().log_level)
    chunks = load_and_split()

    print("\nChunks per file:")
    for source, count in sorted(Counter(c.metadata["source"] for c in chunks).items()):
        print(f"  {source:<28} {count}")

    avg = sum(len(c.page_content) for c in chunks) / len(chunks)
    print(f"\nTotal chunks: {len(chunks)} | average length: {avg:.0f} chars")

    sample = chunks[min(2, len(chunks) - 1)]
    print(f"\nSample chunk {sample.metadata['chunk_id']}:")
    print(f"  metadata: {sample.metadata}")
    print(f"  text    : {sample.page_content[:200]}...")


if __name__ == "__main__":
    main()