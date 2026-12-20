
"""Build the judge LLM and embeddings used by RAGAS."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

from app.core.config import Settings


def build_judge_llm(
    settings: Settings,
    model: str,
) -> LangchainLLMWrapper:
    """Create the Groq LLM used for evaluation."""

    chat = ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=0.0,
        max_tokens=2048,
        max_retries=2,
    )

    return LangchainLLMWrapper(chat)


def build_judge_embeddings(
    settings: Settings,
) -> LangchainEmbeddingsWrapper:
    """Create local Hugging Face embeddings for RAGAS."""

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={
            "device": settings.embedding_device,
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )

    return LangchainEmbeddingsWrapper(embeddings)
