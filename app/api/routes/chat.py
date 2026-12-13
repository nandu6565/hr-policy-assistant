"""POST /chat - grounded RAG answer with citations."""
import logging                 # log grounding + latency per request (never the question text)
import time                    # perf_counter() to measure end-to-end latency
from typing import Annotated   # Annotated[Type, Depends(...)]: type hint + dependency in one

from fastapi import APIRouter, Depends   # APIRouter: group of endpoints; Depends: dependency injection

from app.api.schemas import ChatRequest, ChatResponse, CitationOut   # request/response contract
from app.core import Settings, get_settings          # settings type + provider (model name in response)
from app.rag import RagPipeline, get_rag_pipeline    # pipeline type + provider (tests override it)

logger = logging.getLogger(__name__)    # logger named "app.api.routes.chat"
router = APIRouter(tags=["chat"])       # tags group this endpoint under "chat" in /docs


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,                                                  # validated JSON body
    pipeline: Annotated[RagPipeline, Depends(get_rag_pipeline)],       # injected (fake in tests)
    settings: Annotated[Settings, Depends(get_settings)],              # injected settings
) -> ChatResponse:
    """Answer an employee question using only the HR policy documents."""
    # Plain `def` (not async): the pipeline makes blocking calls (embedding + Groq),
    # so FastAPI runs this in a thread pool and the event loop stays free.
    start = time.perf_counter()
    result = pipeline.answer(req.question, sources=req.sources)   # Groq errors -> api/errors.py
    latency_ms = int((time.perf_counter() - start) * 1000)

    logger.info("Chat | grounded=%s citations=%d latency_ms=%d",
                result.grounded, len(result.citations), latency_ms)

    # Map the internal RagAnswer to the public response contract.
    return ChatResponse(
        answer=result.answer,
        grounded=result.grounded,
        citations=[CitationOut.from_citation(c) for c in result.citations],
        model=settings.groq_model,
        latency_ms=latency_ms,
    )