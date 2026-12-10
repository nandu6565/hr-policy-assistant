"""Send a question to the LLM and return plain text."""
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.llm.client import get_llm
from app.llm.prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def ask_llm(question: str, llm: BaseChatModel | None = None) -> str:
    """Ask one question. `llm` can be injected (e.g. a fake model in tests)."""
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")

    model = llm or get_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    logger.info("Calling LLM | question_chars=%d", len(question))
    response = model.invoke(messages)
    return str(response.content).strip()