"""Rule-based query classifier: decide what kind of message this is before any retrieval."""
import re   # compiled regular expressions for personal-incident patterns and punctuation

from app.classification.schemas import Classification, QueryType   # result type and labels
from app.retrieval.bm25.tokenizer import tokenize                   # same tokenizer BM25 uses (drops stopwords)

# Greetings and small talk. Compared after punctuation is removed, so "Hi!" matches "hi".
_GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "good morning",
              "good afternoon", "good evening", "bye", "ok", "okay"}

# Questions about the assistant itself. Matched against the WHOLE message, so
# "what can you do about my leave" is NOT caught here and goes to policy instead.
_META = {"who are you", "what can you do", "what can you help with", "how can you help"}

# Personal incidents: a person describing harassment or discrimination that happened to them.
# Narrow on purpose: "how do I report harassment" is a policy question, not an incident.
_ESCALATION = [re.compile(p) for p in (
    r"\bi want to (report|complain)\b",                                          # "I want to report my manager"
    r"\bi (was|got|have been|am being|feel)\b.*\b(harass|bully|assault|discriminat|abus)\w*",  # "I was harassed"
    r"\b(harass|bully|assault|discriminat|abus)\w*\b.*\bme\b",                   # "someone is harassing me"
)]

# Strips everything except letters, digits and spaces (used to normalise greetings).
_NON_WORD = re.compile(r"[^\w\s]")


def classify_query(question: str) -> Classification:
    """Return the query type for `question`. Rules run in priority order; the first match wins."""
    text = question.strip().lower()           # normalise case and surrounding spaces
    if not text:
        raise ValueError("question must not be empty")

    # 1) Safety first: an incident is referred to HR, never answered as a policy lookup.
    if any(pattern.search(text) for pattern in _ESCALATION):
        return Classification(QueryType.ESCALATE, "personal incident: refer to HR")

    # 2) Greetings and thanks: punctuation removed, spaces collapsed, then an exact set lookup.
    plain = " ".join(_NON_WORD.sub("", text).split())
    if plain in _GREETINGS:
        return Classification(QueryType.GREETING, "greeting or small talk")

    # 3) Questions about the assistant itself: whole-message match only.
    if plain in _META:
        return Classification(QueryType.META, "question about the assistant")

    # 4) Too little content to search on, once stopwords are removed.
    if len(tokenize(text)) < 2:
        return Classification(QueryType.CLARIFY, "too short to search: ask for more detail")

    # 5) Default: a policy question for the retrieval pipeline.
    return Classification(QueryType.POLICY, "policy question")