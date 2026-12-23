"""POST /chat - grounded RAG answer with citations. Grounded answers are served from the cache when available."""
import logging  # log cache hits and grounding per request (never the question text)
import time  # perf_counter() to measure end-to-end latency
from typing import Annotated  # Annotated[Type, Depends(...)]: type hint + dependency in one

from fastapi import APIRouter, Depends  # APIRouter: group of endpoints; Depends: dependency injection
from opentelemetry import trace  # tracing API: the span that wraps each request
from pydantic import ValidationError  # raised when a stored entry no longer matches the response contract

from app.api.schemas import ChatRequest, ChatResponse, CitationOut  # request/response contract
from app.cache.keys import answer_cache_key  # builds the namespaced, hashed Redis key
from app.cache.provider import get_answer_cache, get_cache_scope  # cache and configuration-scope providers
from app.cache.store import AnswerCache  # the cache interface, used in the signature
from app.core import Settings, get_settings  # settings type + provider (model name in response)
from app.rag import RagPipeline, get_rag_pipeline  # pipeline type + provider (tests override it)

logger = logging.getLogger(__name__)  # logger named "app.api.routes.chat"
router = APIRouter(tags=["chat"])  # tags group this endpoint under "chat" in /docs
tracer = trace.get_tracer(__name__)  # spans created here are named after this module


def _elapsed_ms(start: float) -> int:
    """Milliseconds since start, as an int for the response."""
    return int((time.perf_counter() - start) * 1000)  # perf_counter is monotonic, so it never goes backwards


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,  # validated JSON body
    pipeline: Annotated[RagPipeline, Depends(get_rag_pipeline)],  # injected (fake in tests)
    settings: Annotated[Settings, Depends(get_settings)],  # injected settings
    cache: Annotated[AnswerCache, Depends(get_answer_cache)],  # Redis, or a no-op when caching is off
    scope: Annotated[str, Depends(get_cache_scope)],  # configuration and document version the answer depends on
) -> ChatResponse:
    """Answer an employee question using only the HR policy documents."""
    # Plain `def` (not async): the pipeline makes blocking calls, so FastAPI runs this in a thread pool.
    # The root span for the whole request. The pipeline's spans nest under it.
    with tracer.start_as_current_span("chat.request") as span:
        start = time.perf_counter()  # start the end-to-end timer
        span.set_attribute("chat.question_chars", len(req.question))  # size only, never the text

        # Sources change which chunks are retrieved, so they are part of the key.
        # None and [] both mean "search every file", so both map to the same key.
        sources = sorted(set(req.sources or []))  # deduplicate and sort, so order does not split the cache
        key = answer_cache_key(req.question, f"{scope}|sources={','.join(sources)}")  # namespaced, hashed key

        cached = cache.get(key)  # None on a miss, on a Redis outage, or for a corrupt entry
        if cached is not None:
            try:
                hit = ChatResponse.model_validate(
                    {**cached, "latency_ms": _elapsed_ms(start), "cached": True}  # stored body plus this request's timing
                )
            except ValidationError:
                hit = None  # a stored entry that no longer fits the contract is treated as a miss
            if hit is not None:
                span.set_attribute("cache.hit", True)  # the pipeline was skipped, so there are no rag spans
                logger.info("Chat | cache=hit latency_ms=%d", hit.latency_ms)
                return hit  # answered without calling the pipeline or Groq

        span.set_attribute("cache.hit", False)  # the pipeline runs below and its spans nest here
        result = pipeline.answer(req.question, sources=req.sources)  # Groq errors -> api/errors.py
        response = ChatResponse(
            answer=result.answer,
            grounded=result.grounded,
            citations=[CitationOut.from_citation(c) for c in result.citations],
            model=settings.groq_model,
            latency_ms=_elapsed_ms(start),
            cached=False,
            degraded=result.degraded,  # copy the pipeline's flag into the response
        )
        span.set_attribute("rag.grounded", response.grounded)  # same value the response reports
        logger.info(
            "Chat | cache=miss grounded=%s citations=%d latency_ms=%d",
            response.grounded, len(response.citations), response.latency_ms,
        )

        if response.grounded:
            # Only grounded answers are stored. A refusal is cheap to recompute and must not stick around.
            cache.set(key, response.model_dump(exclude={"latency_ms", "cached"}))  # timing and flag are per request
        return response