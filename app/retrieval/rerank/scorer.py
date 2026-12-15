"""Relevance scorers for reranking: (question, passage) -> relevance score in 0..1."""
import logging                  # log when the (large) model is loaded
from functools import lru_cache # load the cross-encoder once per process
from typing import Any, Protocol   # Any: model type (avoid importing torch at module load);
                                   # Protocol: structural interface for scorers

from app.core import get_settings   # RERANKER_MODEL and device from .env

logger = logging.getLogger(__name__)   # logger named "app.retrieval.rerank.scorer"


class Scorer(Protocol):
    """Anything that can score how well each text answers a query."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return one relevance score per text, in the same order (higher = more relevant)."""
        ...


class CrossEncoderScorer:
    """Scores (query, text) pairs with a cross-encoder model."""

    def __init__(self, model: Any, batch_size: int = 16) -> None:
        # `model` is a sentence_transformers.CrossEncoder (or any object with .predict()).
        # Typed as Any so this module doesn't import torch until a model is actually loaded.
        self.model = model
        self.batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []                                    # nothing to score -> skip the model
        # A cross-encoder reads question and passage TOGETHER, as one input pair.
        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]                # numpy float32 -> plain Python float


@lru_cache
def get_scorer() -> CrossEncoderScorer:
    """App-wide scorer, loaded once (first call downloads the model if not cached)."""
    # Heavy imports inside the function: only paid for when reranking is enabled.
    import torch                                         # provides the Sigmoid activation
    from sentence_transformers import CrossEncoder       # the reranking model class

    settings = get_settings()
    logger.info("Loading reranker %s on %s", settings.reranker_model, settings.embedding_device)
    model = CrossEncoder(
        settings.reranker_model,
        device=settings.embedding_device,                # same device setting as embeddings
        activation_fn=torch.nn.Sigmoid(),                # raw logits -> probabilities in 0..1
    )
    return CrossEncoderScorer(model)