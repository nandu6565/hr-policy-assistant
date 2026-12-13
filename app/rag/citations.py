"""Turn the raw LLM text into a validated RagAnswer."""
import logging   # warn when the model cites non-existent excerpts or cites nothing
import re        # regular expressions: find [1], [1, 3] markers and tidy extra spaces

from app.rag.prompts import NOT_FOUND_MESSAGE     # same refusal text the prompt tells the LLM to use
from app.rag.schemas import Citation, RagAnswer   # types we build from the raw LLM output
from app.retrieval import RetrievedChunk          # the excerpts that citation numbers refer to

logger = logging.getLogger(__name__)   # logger named "app.rag.citations"

# Matches [1], [12], and grouped forms like [1, 3] or [1,3].
#   \[ ... \]               literal square brackets
#   \d+                     one number
#   (?:\s*,\s*\d+)*         optionally more ", number" parts
# re.compile builds the pattern once at import time instead of on every call.
_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# First sentence of the refusal, lower-cased: "i couldn't find this in the hr policies".
# Matching only this part tolerates small variations in the model's wording.
_NOT_FOUND_KEY = NOT_FOUND_MESSAGE.lower().split(".")[0]


def is_not_found(answer: str) -> bool:
    """True if the LLM used the refusal sentence (even with small variations)."""
    # LLMs often output a curly apostrophe (couldn’t); normalise it to a straight one.
    normalised = answer.lower().replace("’", "'")
    return _NOT_FOUND_KEY in normalised


def clean_citations(answer: str, max_number: int) -> tuple[str, list[int]]:
    """Keep only citation numbers 1..max_number; return cleaned text + numbers used.

    "[1, 5]" with 2 excerpts -> "[1]";   "[9]" -> removed entirely.
    Numbers are returned in order of first appearance, without duplicates.
    """
    used: list[int] = []   # valid citation numbers, in order of first appearance

    def _replace(match: re.Match[str]) -> str:
        """Called by re.sub for every [...] found; its return value replaces the match."""
        # "1, 3" -> [1, 3]   (int() ignores the surrounding spaces)
        numbers = [int(part) for part in match.group(1).split(",")]
        # Only numbers that point to an excerpt that actually exists are valid.
        valid = [n for n in numbers if 1 <= n <= max_number]

        # Remember each valid number once, keeping first-appearance order.
        for n in valid:
            if n not in used:
                used.append(n)

        # Hallucinated citations are worth monitoring, so log them.
        if len(valid) < len(numbers):
            logger.warning("Removed invalid citation(s) %s (only %d excerpts)",
                           sorted(set(numbers) - set(valid)), max_number)

        # Normalise to one format: "[1, 3]" -> "[1][3]"; nothing valid -> "" (removed).
        return "".join(f"[{n}]" for n in valid)

    # Replace every citation marker using _replace.
    cleaned = _CITATION_PATTERN.sub(_replace, answer)
    # Removing a marker can leave "word  ." -> collapse double spaces and " ." gaps.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).replace(" .", ".").strip()
    return cleaned, used


def parse_answer(raw: str, chunks: list[RetrievedChunk]) -> RagAnswer:
    """Convert raw LLM output into a RagAnswer with resolved, validated citations."""
    # 1) Empty output or a refusal -> always return OUR standard refusal text,
    #    so users see consistent wording even if the model phrased it slightly differently.
    if not raw.strip() or is_not_found(raw):
        return RagAnswer(answer=NOT_FOUND_MESSAGE, grounded=False, retrieved=len(chunks))

    # 2) Keep only valid citation numbers.
    text, numbers = clean_citations(raw, max_number=len(chunks))

    # 3) Resolve each number to the chunk it referred to: [1] -> chunks[0] (lists start at 0).
    citations = [Citation(number=n, chunk=chunks[n - 1]) for n in numbers]

    # 4) An answer with no valid citation may come from outside knowledge -> flag it.
    if not citations:
        logger.warning("Answer has no valid citations; marking as ungrounded")

    return RagAnswer(answer=text, citations=citations,
                     grounded=bool(citations), retrieved=len(chunks))