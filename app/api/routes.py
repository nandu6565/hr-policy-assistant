"""HTTP endpoints. Thin: validate -> call business logic -> shape the response."""
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.schemas import ChatRequest, ChatResponse
from app.core import Settings, get_settings
from app.llm import ask_llm, get_llm

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness check for load balancers / Docker / Kubernetes."""
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    """Answer an employee question (plain LLM for now; RAG from Step 8)."""
    start = time.perf_counter()
    answer = ask_llm(req.question, llm=llm)          # Groq errors -> api/errors.py
    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info("Chat answered | latency_ms=%d", latency_ms)
    return ChatResponse(answer=answer, model=settings.groq_model, latency_ms=latency_ms)