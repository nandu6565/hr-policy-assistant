"""Query expanders: ask the LLM for extra queries (multi-query paraphrases, or a HyDE passage)."""
import re                                                    # strip list numbering and bullets from replies
from typing import Any, Protocol                             # Any: the chat reply; Protocol: expander interface

from langchain_core.language_models import BaseChatModel     # type of the injected chat model
from langchain_core.messages import HumanMessage, SystemMessage   # message types for llm.invoke()

# Leading markers that models add to list answers: "1." "2)" "-" "*" "•".
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")

# Instruction for multi-query: paraphrases that keep the meaning but change the words.
PARAPHRASE_SYSTEM = (
    "Rewrite the user's HR policy question {count} different ways. Use different wording, "
    "keep the same meaning, and use everyday words a policy might not use. "
    "Output one rewrite per line, with no numbering and no explanations."
)

# Instruction for HyDE: a passage written in policy style, so it matches the documents' vocabulary.
HYDE_SYSTEM = (
    "Write three sentences, in the style of an HR policy document, that would answer the "
    "user's question. Output only those sentences."
)


class QueryExpander(Protocol):
    """Anything that turns one question into extra queries to search with."""

    def expand(self, question: str) -> list[str]:
        """Return extra queries. The original question is NOT included; the retriever adds it."""
        ...


def parse_paraphrases(text: str, limit: int) -> list[str]:
    """Turn a model's list answer into clean queries: no numbering, no quotes, no duplicates, at most `limit`."""
    seen: set[str] = set()           # lowercase versions already kept, for de-duplication
    queries: list[str] = []
    for line in text.splitlines():
        cleaned = _LIST_MARKER.sub("", line).strip().strip('"')   # remove marker, spaces and quotes
        if not cleaned:
            continue                   # blank or marker-only line
        key = cleaned.lower()
        if key in seen:
            continue                   # same query twice
        seen.add(key)
        queries.append(cleaned)
        if len(queries) == limit:
            break                      # enough paraphrases
    return queries


def _reply_text(response: Any) -> str:
    """Return the model's reply as plain text. Chat models may return a string or a list of parts."""
    content = response.content
    return content if isinstance(content, str) else " ".join(str(part) for part in content)


class ParaphraseExpander:
    """Multi-query: the LLM rewrites the question several ways."""

    def __init__(self, llm: BaseChatModel, count: int = 3) -> None:
        if count < 1:
            raise ValueError("count must be >= 1")
        self.llm = llm                 # the chat model used for rewriting
        self.count = count             # how many rewrites to ask for

    def expand(self, question: str) -> list[str]:
        response = self.llm.invoke([
            SystemMessage(content=PARAPHRASE_SYSTEM.format(count=self.count)),   # the instruction
            HumanMessage(content=question),                                      # the question itself
        ])
        return parse_paraphrases(_reply_text(response), self.count)


class HydeExpander:
    """HyDE: the LLM writes a hypothetical policy passage, which is then searched instead of the question."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm                 # the chat model used for drafting

    def expand(self, question: str) -> list[str]:
        response = self.llm.invoke([
            SystemMessage(content=HYDE_SYSTEM),       # ask for policy-style wording
            HumanMessage(content=question),
        ])
        passage = _reply_text(response).strip()
        return [passage] if passage else []           # an empty reply adds no extra query


def build_expander(mode: str, llm: BaseChatModel | None, count: int = 3) -> QueryExpander | None:
    """Map the QUERY_EXPANSION setting to an expander. Returns None when expansion is off."""
    if mode == "none":
        return None
    if llm is None:
        raise ValueError("an LLM is required for query expansion")
    if mode == "multi":
        return ParaphraseExpander(llm, count)
    if mode == "hyde":
        return HydeExpander(llm)
    raise ValueError(f"unknown query expansion mode: {mode!r}")