"""Parent store: builds one parent per markdown section and finds the parent that holds a given child chunk."""
import logging                       # log how many sections were loaded
from dataclasses import dataclass    # a small immutable record for each parent
from pathlib import Path             # read every markdown file in the docs folder

logger = logging.getLogger(__name__)  # logger named "app.retrieval.parent.store"

PARENT_HEADING = "## "               # each level-2 heading starts a new parent section
MIN_MATCH_CHARS = 40                 # shorter child texts are too generic to match reliably


@dataclass(frozen=True)              # frozen: a parent never changes after it is built
class Parent:
    """One section of one document: the unit that is sent to the LLM."""

    parent_id: str                   # unique id, for example "leave_policy.md#1"
    source: str                      # the file name the section came from
    title: str                       # the document title (first "# " line, or a name derived from the file)
    text: str                        # the full section text, heading included


def split_into_parents(source: str, markdown: str, default_title: str) -> list[Parent]:
    """Split one markdown document at its level-2 headings. Text before the first heading becomes its own parent."""
    title: str | None = None         # the document title, filled from the first "# " line
    blocks: list[list[str]] = [[]]   # blocks[0] holds text before the first "## " heading

    for line in markdown.splitlines():
        if title is None and line.startswith("# "):
            title = line[2:].strip()   # take the document title
            continue                   # the title line itself is not body text
        if line.startswith(PARENT_HEADING):
            blocks.append([line])      # a new section begins; keep its heading line
        else:
            blocks[-1].append(line)    # ordinary line belongs to the current section

    doc_title = title or default_title
    parents: list[Parent] = []
    for block in blocks:
        text = "\n".join(block).strip()
        if text:                       # skip empty sections, such as a blank intro
            parents.append(Parent(
                parent_id=f"{source}#{len(parents)}",   # the index is the number of parents so far
                source=source,
                title=doc_title,
                text=text,
            ))
    return parents


def _normalise(text: str) -> str:
    """Make text comparable: collapse all whitespace and ignore case."""
    return " ".join(text.split()).lower()


class ParentStore:
    """Holds every parent and answers 'which section contains this child chunk?'."""

    def __init__(self, parents: list[Parent]) -> None:
        self._parents = list(parents)   # private copy so callers cannot change it later
        # Precompute the normalised text once, so each lookup only does a substring check.
        self._normalised = {p.parent_id: _normalise(p.text) for p in self._parents}

    @property
    def parents(self) -> tuple[Parent, ...]:
        """Read-only view of the loaded parents (useful for tests and logging)."""
        return tuple(self._parents)

    @classmethod
    def from_dir(cls, docs_dir: Path | str) -> "ParentStore":
        """Load every markdown file in the folder and split each into parent sections."""
        root = Path(docs_dir)
        parents: list[Parent] = []
        for path in sorted(root.glob("*.md")):      # sorted: the same order on every machine
            markdown = path.read_text(encoding="utf-8")
            default_title = path.stem.replace("_", " ").title()   # "leave_policy" -> "Leave Policy"
            parents.extend(split_into_parents(path.name, markdown, default_title))
        logger.info("Parent | documents=%d parents=%d", len(list(root.glob("*.md"))), len(parents))
        return cls(parents)

    def find(self, child_text: str) -> Parent | None:
        """Return the first parent whose text contains the child text, or None if no single section does."""
        needle = _normalise(child_text)
        if len(needle) < MIN_MATCH_CHARS:
            return None                 # too short to identify a section reliably
        for parent in self._parents:
            if needle in self._normalised[parent.parent_id]:   # substring check on normalised text
                return parent
        return None                     # a chunk spanning two sections keeps its own text