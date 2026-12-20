"""Build the judge LLM and embeddings that RAGAS uses to score answers."""

# cast: tells the type checker a value has a given type, with no runtime effect.
from typing import cast

# Embeddings: LangChain base class that RAGAS's embeddings adapter expects. Used only in a cast.
from langchain_core.embeddings import Embeddings
# BaseLanguageModel: LangChain base class that RAGAS's LLM adapter expects. Used only in a cast.
from langchain_core.language_models import BaseLanguageModel
# ChatGroq: LangChain chat model wrapper for Groq's API. Same provider as the generator.
from langchain_groq import ChatGroq
# HuggingFaceEmbeddings: LangChain wrapper for local sentence-transformers models.
from langchain_huggingface import HuggingFaceEmbeddings
# LangchainEmbeddingsWrapper: adapts a LangChain embeddings object to RAGAS's embeddings interface.
from ragas.embeddings import LangchainEmbeddingsWrapper
# LangchainLLMWrapper: adapts a LangChain chat model to RAGAS's LLM interface.
from ragas.llms import LangchainLLMWrapper

# Settings: typed configuration from Step 1. Holds the API key and model names.
from app.core.config import Settings


def build_judge_llm(settings: Settings, model: str) -> LangchainLLMWrapper:
    """Create the Groq LLM that RAGAS uses to judge generated answers."""

    chat = ChatGroq(
        model=model,                                   # judge model; the CLI can override the generator's
        api_key=settings.groq_api_key,                 # SecretStr passed through; ChatGroq unwraps it itself
        temperature=0.0,                               # deterministic judgments make reruns comparable
        max_tokens=2048,                               # RAGAS returns JSON lists; 1024 can truncate them
        reasoning_effort="low",                        # same setting as the generator (Step 3)
        max_retries=2,                                 # LangChain retries transient 429 and 5xx errors
    )

    # TEMPORARY: this cast hides a langchain-core version mismatch between ragas and langchain-groq.
    # It is a stopgap. Remove it once the dependency path is decided, and check Pylance afterwards.
    return LangchainLLMWrapper(cast(BaseLanguageModel, chat))


def build_judge_embeddings(settings: Settings) -> LangchainEmbeddingsWrapper:
    """Create the Hugging Face embeddings used by RAGAS for answer relevancy."""

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,                  # same model as retrieval (Step 4)
        model_kwargs={
            "device": settings.embedding_device,              # "cpu" on this machine
        },
        encode_kwargs={
            "normalize_embeddings": True,                     # cosine similarity needs unit vectors
        },
    )

    # TEMPORARY: same langchain-core version mismatch as the LLM cast above.
    # Remove once the dependency path is decided.
    return LangchainEmbeddingsWrapper(cast(Embeddings, embeddings))