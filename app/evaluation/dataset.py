"""Load the labelled questions from JSONL and check their section names against the docs."""
import json                                              # parse one JSON object per line
from collections.abc import Iterable                     # input type for the section checks
from dataclasses import dataclass                        # a small immutable record for each question
from pathlib import Path                                 # read the dataset file

from app.retrieval.parent import Parent                  # the section records built from the docs


@dataclass(frozen=True)                                  # frozen: a loaded case never changes during a run
class EvalCase:
    """One labelled question. An empty `relevant` tuple marks an out-of-scope question."""

    question: str                                        # the question text, trimmed
    relevant: tuple[str, ...]                            # correct section names, lower-cased


def load_dataset(path: Path | str) -> list[EvalCase]:
    """Read the JSONL file, skip blank lines, and reject malformed or duplicate entries."""
    text = Path(path).read_text(encoding="utf-8")        # the whole file: it is small
    cases: list[EvalCase] = []
    seen: set[str] = set()                               # lower-cased questions, to catch duplicates

    for number, line in enumerate(text.splitlines(), start=1):   # numbers start at 1 for error messages
        if not line.strip():
            continue                                     # blank lines are allowed between entries
        try:
            record = json.loads(line)                    # one object per line
        except json.JSONDecodeError as error:
            raise ValueError(f"line {number}: invalid JSON ({error})") from error

        question = str(record.get("question", "")).strip()
        if not question:
            raise ValueError(f"line {number}: question is empty")
        key = question.lower()
        if key in seen:
            raise ValueError(f"line {number}: duplicate question {question!r}")
        seen.add(key)

        relevant = tuple(str(name).strip().lower() for name in record.get("relevant_sections", []))
        if any(not name for name in relevant):
            raise ValueError(f"line {number}: empty section name")
        cases.append(EvalCase(question=question, relevant=relevant))
    return cases


def known_section_names(parents: Iterable[Parent]) -> set[str]:
    """Collect the section names that exist in the docs: the text of each level-2 heading, lower-cased."""
    names: set[str] = set()
    for parent in parents:
        first_line = parent.text.split("\n", 1)[0].strip()   # a parent's text starts with its heading
        if first_line.startswith("## "):                     # intro blocks have no level-2 heading
            names.add(first_line[3:].strip().lower())
    return names


def unknown_sections(cases: Iterable[EvalCase], known: set[str]) -> list[tuple[str, str]]:
    """Return (question, section) pairs whose section name does not exist in the docs."""
    return [
        (case.question, section)
        for case in cases
        for section in case.relevant
        if section not in known
    ]