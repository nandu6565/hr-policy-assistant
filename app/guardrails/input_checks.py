"""Input guardrails: reject empty, oversized and obvious prompt-injection questions before any retrieval or LLM work."""
import re  # regular expressions for the injection patterns
from app.guardrails.result import GuardrailResult, block, ok  # result helpers

MAX_QUESTION_CHARS = 500  # generous for a policy question; longer input is usually pasted content
INJECTION_PATTERNS = [  # heuristics only: one layer of defence, since users can rephrase
    re.compile(r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)", re.IGNORECASE),  # classic override phrase
    re.compile(r"(reveal|show|print|repeat) (your |the )?system prompt", re.IGNORECASE),  # prompt-extraction attempts
    re.compile(r"you are now\b", re.IGNORECASE),  # persona-override attempts
    re.compile(r"</?(system|assistant)>", re.IGNORECASE),  # fake chat-role tags pasted into the question
]


def check_question(question: str) -> GuardrailResult:
    """Return allowed, or a block reason: empty, too_long, or prompt_injection."""
    stripped = question.strip()  # ignore surrounding whitespace when measuring and matching
    if not stripped:  # nothing to answer
        return block("empty")
    if len(stripped) > MAX_QUESTION_CHARS:  # cap cost and abuse from very long input
        return block("too_long")
    for pattern in INJECTION_PATTERNS:  # check each heuristic in turn
        if pattern.search(stripped):  # a match means the text looks like an instruction to the model
            return block("prompt_injection")
    return ok()  # passed every check