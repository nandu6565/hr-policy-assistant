"""User-facing texts for requests the guardrails refuse."""

# Shown when the question itself is refused (empty, too long, or an injection attempt).
INPUT_REJECTED_MESSAGE = (
    "I can't process that question. Please ask about a specific HR policy, for example leave or benefits."
)

# Shown when the generated answer fails validation (empty, leaked prompt text, or uncited).
OUTPUT_REJECTED_MESSAGE = (
    "I couldn't produce a reliable answer for that question. Please rephrase it or check the policy documents directly."
)