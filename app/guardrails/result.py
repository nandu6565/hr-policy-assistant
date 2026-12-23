"""Result type shared by every guardrail check."""
from dataclasses import dataclass  # frozen result container


@dataclass(frozen=True)  # frozen: a check result must not change after it is produced
class GuardrailResult:
    """Outcome of one check: whether processing may continue, and why not."""

    allowed: bool  # True when the input or output may continue
    reason: str = ""  # short machine-readable code such as "too_long"; empty when allowed


def ok() -> GuardrailResult:
    """Build a passing result."""
    return GuardrailResult(allowed=True)  # no reason needed when allowed


def block(reason: str) -> GuardrailResult:
    """Build a blocking result with a reason code the caller can log and test."""
    return GuardrailResult(allowed=False, reason=reason)  # reason is a stable code, not a sentence