"""BM25 scoring over an in-memory corpus of chunks."""
from langchain_core.documents import Document   # corpus items: text + metadata (chunk_id, source...)
from rank_bm25 import BM25Okapi                 # standard BM25 ("Okapi") implementation

from app.retrieval.bm25.tokenizer import tokenize   # same tokenizer for documents AND queries


class BM25Index:
    """Holds the tokenized corpus and scores it against queries."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        # Keep our own copy so later changes to the caller's list can't affect the index.
        self.documents: list[Document] = list(documents)

        # BM25 works on tokens: tokenize every chunk ONCE, at build time.
        tokenized_corpus = [tokenize(doc.page_content) for doc in self.documents]

        # k1 = term-frequency saturation (repeating a word helps, but less and less).
        # b  = length normalisation (0 = ignore chunk length, 1 = fully normalise).
        # BM25Okapi crashes on an empty corpus, so only build it when we have documents.
        self._bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b) if self.documents else None

    def __len__(self) -> int:
        """Number of chunks in the index (len(index))."""
        return len(self.documents)

    def score(self, query: str) -> list[tuple[Document, float]]:
        """Score every chunk for the query; return (document, score) pairs, best first."""
        query_tokens = tokenize(query)
        # Nothing searchable (empty corpus, or the query was only stopwords) -> no results.
        if self._bm25 is None or not query_tokens:
            return []

        # One score per document, in corpus order (a numpy array).
        scores = self._bm25.get_scores(query_tokens)

        # Pair each document with its score (float() converts numpy floats to plain Python).
        pairs = [(doc, float(score)) for doc, score in zip(self.documents, scores)]
        # Highest score first.
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)