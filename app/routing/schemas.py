"""Result type for routed answers."""
from dataclasses import dataclass          # frozen result container
from typing import Literal                 # limits handled_by to the two known paths

from app.classification import QueryType   # the label that chose the route
from app.rag.schemas import RagAnswer      # the full RAG result, used for policy questions


@dataclass(frozen=True)   # frozen: a routed answer is a record of one decision and must not change
class RoutedAnswer:
    """The answer to one question, plus which path produced it."""

    query_type: QueryType                                # the classification that chose the route
    answer: str                                          # the text to show the user
    handled_by: Literal["rag", "canned"]                 # "rag" = retrieval + LLM, "canned" = fixed reply
    rag: RagAnswer | None = None                         # full RAG result; present only for policy questions