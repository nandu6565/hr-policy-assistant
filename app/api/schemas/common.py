"""Field types shared by several request models."""
from typing import Annotated

from pydantic import AfterValidator, Field


def _strip_and_require_text(value: str) -> str:
    """Trim whitespace; reject questions that are only spaces."""
    value = value.strip()
    if not value:
        raise ValueError("question must not be blank")
    return value


# A reusable "question" field: 1-2000 chars, trimmed, not blank.
Question = Annotated[str, Field(min_length=1, max_length=2000),
                     AfterValidator(_strip_and_require_text)]