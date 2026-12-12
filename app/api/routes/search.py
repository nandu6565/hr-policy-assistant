"""POST /search - inspect retrieval results directly (no LLM involved)."""
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.schemas import SearchHit, SearchRequest, SearchResponse
from app.retrieval import Retriever, get_retriever

logger = logging.getLogger(__name__)
router = APIRouter(tags=["retrieval"])


@router.post("/search", response_model=SearchResponse)
def search(
    req: SearchRequest,
    retriever: Annotated[Retriever, Depends(get_retriever)],
) -> SearchResponse:
    """Return the chunks the RAG pipeline would see for this question."""
    start = time.perf_counter()
    chunks = retriever.retrieve(req.question, sources=req.sources, top_k=req.top_k)
    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info("Search | hits=%d latency_ms=%d", len(chunks), latency_ms)
    return SearchResponse(
        question=req.question,
        hits=[SearchHit.from_chunk(chunk) for chunk in chunks],
        latency_ms=latency_ms,
    )