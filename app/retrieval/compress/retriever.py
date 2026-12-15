"""CompressingRetriever: keep the most query-relevant sentences of each retrieved chunk."""
import logging                                    # one summary line per query (chars before/after)
import time                                       # latency measurement
from dataclasses import replace                   # copy a frozen RetrievedChunk with shorter text

from app.retrieval.base import Retriever                      # protocol of the wrapped retriever
from app.retrieval.compress.splitter import split_sentences   # chunk text -> sentences
from app.retrieval.rerank.scorer import Scorer                # reuse the Step 11 scorer protocol
from app.retrieval.schemas import RetrievedChunk              # result type

logger = logging.getLogger(__name__)   # logger named "app.retrieval.compress.retriever"


class CompressingRetriever:
    """Decorator: retrieve chunks as usual, then shorten each one to its best sentences."""

    def __init__(
        self,
        base: Retriever,
        scorer: Scorer,
        max_sentences: int = 2,
        min_score: float = 0.0,
    ) -> None:
        # ---- validate configuration once ----
        if max_sentences < 1:
            raise ValueError("max_sentences must be >= 1")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1 (sigmoid relevance)")
        self.base = base                      # the wrapped retriever (usually the reranker)
        self.scorer = scorer                  # the cross-encoder used to score sentences
        self.max_sentences = max_sentences    # how many sentences to keep per chunk
        self.min_score = min_score            # optional floor; 0.0 keeps the top N regardless

    def retrieve(
        self,
        query: str,
        sources: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Get chunks from the base retriever, then keep only the relevant sentences of each."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        start = time.perf_counter()

        # 1) Retrieve the normal way. If nothing is retrieved, there is nothing to compress.
        chunks = self.base.retrieve(query, sources=sources, top_k=top_k)
        if not chunks:
            return []

        # 2) Split every chunk into sentences. Fall back to the whole text if splitting finds nothing.
        plans: list[list[str]] = [split_sentences(c.text) or [c.text.strip()] for c in chunks]
        flat: list[str] = [sentence for sents in plans for sentence in sents]

        # 3) Score ALL sentences in one batched model call (not one call per chunk).
        scores = self.scorer.score(query, flat)
        if len(scores) != len(flat):
            raise RuntimeError("scorer returned a different number of scores than sentences")

        # 4) Walk the flat score list back into per-chunk groups, in the same order it was built.
        compressed: list[RetrievedChunk] = []
        cursor = 0
        for chunk, sents in zip(chunks, plans):
            chunk_scores = scores[cursor:cursor + len(sents)]
            cursor += len(sents)

            # Best-scored sentences first; tie-break on position so results are deterministic.
            ranked = sorted(range(len(sents)), key=lambda j: (-chunk_scores[j], j))
            # Keep the top N that also meet the floor, then restore the ORIGINAL order.
            keep = sorted(j for j in ranked[: self.max_sentences] if chunk_scores[j] >= self.min_score)
            if not keep:
                continue                      # no sentence in this chunk is relevant -> drop the chunk

            text = " ".join(sents[j] for j in keep)
            # replace() keeps chunk_id, source, title, section, score and found_by; only text changes.
            compressed.append(replace(chunk, text=text))

        # 5) Log how much text was removed, so the saving can be measured.
        chars_before = sum(len(c.text) for c in chunks)
        chars_after = sum(len(c.text) for c in compressed)
        logger.info(
            "Compress | chunks=%d kept=%d sentences=%d chars_before=%d chars_after=%d latency_ms=%.0f",
            len(chunks), len(compressed), len(flat), chars_before, chars_after,
            (time.perf_counter() - start) * 1000,
        )
        return compressed