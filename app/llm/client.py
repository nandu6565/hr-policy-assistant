"""Build the Groq chat model. The ONLY file that knows about Groq configuration."""
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from app.core import get_settings


@lru_cache
def get_llm() -> BaseChatModel:
    """Create the Groq chat model once and reuse it (it holds an HTTP client)."""
    settings = get_settings()
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,            # deterministic, factual answers
        max_tokens=1024,          # reasoning models need headroom: thinking + answer
        reasoning_effort="low",   # short internal reasoning -> faster, cheaper
        timeout=30,               # seconds before giving up
        max_retries=2,            # retry transient 429 / 5xx errors
    )