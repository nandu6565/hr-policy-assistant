"""Plain types shared by the answer-quality code. No app imports here, so the RAGAS side can load them alone."""

# dataclass: generates __init__ and __eq__ for a small record. frozen=True makes instances immutable.
from dataclasses import dataclass
# Callable: type hint for any function that takes a question and returns an AnswerWithContexts.
from typing import Callable


@dataclass(frozen=True)
class AnswerWithContexts:
    """One answered question plus the context strings the answer cites."""

    # The final answer text the user would see.
    answer: str
    # Text of each cited chunk, in citation order. A tuple keeps the record immutable.
    contexts: tuple[str, ...]


# Type alias so samples.py accepts any answering function. Tests pass fakes through this same type.
AnswerFn = Callable[[str], AnswerWithContexts]