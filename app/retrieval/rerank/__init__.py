"""Second-stage reranking: re-score first-stage candidates with a cross-encoder."""
from app.retrieval.rerank.retriever import RerankingRetriever   # wraps any Retriever
from app.retrieval.rerank.scorer import (
    CrossEncoderScorer,   # real implementation (sentence-transformers CrossEncoder)
    Scorer,               # protocol: score(query, texts) -> list[float]
    get_scorer,           # cached scorer built from settings
)

__all__ = ["RerankingRetriever", "Scorer", "CrossEncoderScorer", "get_scorer"]