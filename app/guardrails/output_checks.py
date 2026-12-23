"""Output guardrails: check the generated answer before it reaches the user or the cache."""
import re  # find citation markers such as [1] in the answer
from app.guardrails.result import GuardrailResult, block, ok  # result helpers

CITATION_MARKER = re.compile(r"\[\d+\]")  # matches [1], [2], ... as the grounded prompt asks the model to write them
LEAK_MARKERS = (
    "system prompt",
    "internal instructions",
    "hidden instructions",
)  # phrases that suggest the model is echoing its instructions


def check_answer(answer: str, grounded: bool) -> GuardrailResult:
    """Return allowed, or a block reason: empty_answer, possible_leak, or missing_citation."""
    text = answer.strip()  # measure the answer without surrounding whitespace
    if not text:  # an empty reply is never useful
        return block("empty_answer")
    lowered = text.lower()  # case-insensitive leak check
    if any(marker in lowered for marker in LEAK_MARKERS):  # the model is discussing its own instructions
        return block("possible_leak")
    if grounded and not CITATION_MARKER.search(text):  # a grounded answer must cite at least one source
        return block("missing_citation")
    return ok()  # passed every check