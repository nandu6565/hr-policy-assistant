"""Demo semantic search by hand: python -m app.embeddings"""
from app.core import get_settings, setup_logging
from app.embeddings import embed_chunks, embed_query, get_embeddings, rank_by_similarity
from app.ingestion import load_and_split

QUESTIONS = [
    "I'm unwell, how many paid days off can I take?",   # no word "sick" in the question
    "Can I expense a taxi on a work trip?",             # "taxi" vs "cab", "expense" vs "reimbursed"
    "I clicked a suspicious link in an email, what now?",
]


def main() -> None:
    setup_logging(get_settings().log_level)
    chunks = load_and_split()
    model = get_embeddings()
    vectors = embed_chunks(chunks, model)
    print(f"\n{len(vectors)} chunks -> vectors of dimension {len(vectors[0])}")

    for question in QUESTIONS:
        q_vec = embed_query(question, model)
        print(f"\nQ: {question}")
        for index, score in rank_by_similarity(q_vec, vectors, top_k=3):
            meta = chunks[index].metadata
            print(f"   {score:.3f}  {meta['chunk_id']:<26} ({meta['section']})")


if __name__ == "__main__":
    main()