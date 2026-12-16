"""Result types for query classification."""
from dataclasses import dataclass   # frozen container for the classification result
from enum import Enum               # a fixed, typo-proof set of query labels


class QueryType(str, Enum):
    """What kind of message the user sent. Inherits from str so it prints and serialises cleanly."""

    POLICY = "policy"        # a question the HR policies may answer -> retrieval (the default)
    GREETING = "greeting"    # hi, thanks, bye -> a short friendly reply, no retrieval
    META = "meta"            # questions about the assistant itself -> describe capabilities
    CLARIFY = "clarify"      # too vague to search on -> ask the user for more detail
    ESCALATE = "escalate"    # a personal incident -> refer to HR, never answer as a policy lookup


@dataclass(frozen=True)   # frozen: a classification is a fact about one message and must not change
class Classification:
    """The label for one question, plus why it was chosen."""

    query_type: QueryType   # which of the five labels applies
    reason: str             # short, human-readable explanation of the rule that fired