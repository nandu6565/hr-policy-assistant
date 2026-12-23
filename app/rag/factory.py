"""Build the app-wide RAG pipeline from settings."""
from functools import lru_cache  # build the pipeline once per process and reuse it

from app.core import get_settings  # reads MAX_CONTEXT_CHARS from .env
from app.llm import get_llm  # cached Groq chat model
from app.rag.pipeline import RagPipeline  # the class we instantiate
from app.retrieval import get_retriever  # cached retriever: embeddings + ChromaDB
from app.tools.policy_lookup import get_policy_lookup  # cached section lookup over the docs folder


@lru_cache
def get_rag_pipeline() -> RagPipeline:
    """Cached pipeline: one retriever, one LLM client and one policy lookup, shared by all requests.

    FastAPI's Depends(get_rag_pipeline) calls this; tests override it with fakes.
    """
    return RagPipeline(
        retriever=get_retriever(),
        llm=get_llm(),
        max_context_chars=get_settings().max_context_chars,
        policy=get_policy_lookup(),  # pass None here to turn the section tools off
    )