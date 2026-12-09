"""Groq LLM connection (via LangChain). The ONLY module that knows about Groq."""
import logging
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an HR policy assistant for company employees. "
    "Answer clearly and briefly. If you don't know the answer, say so."
)


@lru_cache
def get_llm() -> BaseChatModel:
    """Create the Groq chat model once and reuse it (it holds an HTTP client)."""
    settings = get_settings()
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,   # SecretStr is accepted directly
        temperature=0,                   # deterministic, factual answers
        max_tokens=512,                  # cap answer length (and cost)
        timeout=30,                      # seconds before giving up on a request
        max_retries=2,                   # retry transient errors (429 / 5xx)
    )


def ask_llm(question: str, llm: BaseChatModel | None = None) -> str:
    """Send one question to the LLM and return the answer text.

    `llm` can be injected (e.g. a fake model in tests); defaults to Groq.
    """
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")

    model = llm or get_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    logger.info("Calling LLM | question_chars=%d", len(question))
    response = model.invoke(messages)
    return str(response.content).strip()


if __name__ == "__main__":                       # manual check: python -m app.llm
    import groq

    logging.basicConfig(level=get_settings().log_level)
    try:
        print(ask_llm("In one sentence, what does an HR leave policy cover?"))
    except groq.AuthenticationError:
        print("Groq rejected the API key - check GROQ_API_KEY in .env")
    except groq.RateLimitError:
        print("Rate limited by Groq - wait a minute and retry")
    except groq.APIConnectionError:
        print("Could not reach Groq - check your internet/proxy")