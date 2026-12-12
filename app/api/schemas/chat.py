"""Schemas for POST /chat."""
from pydantic import BaseModel

from app.api.schemas.common import Question


class ChatRequest(BaseModel):
    question: Question


class ChatResponse(BaseModel):
    answer: str
    model: str
    latency_ms: int