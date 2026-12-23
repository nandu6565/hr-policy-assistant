"""Read-only lookups over the HR policy documents: list a file's sections, or fetch one section's full text."""
from dataclasses import dataclass  # frozen result type for tool outcomes
from functools import lru_cache  # build the lookup once per process

from app.core import get_settings  # docs_dir: the folder the policy files live in
from app.retrieval.parent.store import PARENT_HEADING, Parent, ParentStore  # section records and loader
from app.retrieval.schemas import RetrievedChunk  # the evidence type that citations point to


@dataclass(frozen=True)  # frozen: an outcome never changes after a tool returns it
class ToolOutcome:
    """What a tool returns: text for the model, plus any passages to add as numbered evidence."""

    text: str  # the message the model reads (listings, section text or an error)
    passages: tuple[RetrievedChunk, ...] = ()  # new evidence; empty for listings and errors


def section_title(parent: Parent) -> str:
    """The heading text of a section, e.g. 'Sick Leave'. Empty for text before the first heading."""
    first_line = parent.text.splitlines()[0] if parent.text else ""  # a section starts with its heading line
    if first_line.startswith(PARENT_HEADING):  # "## " marks a level-2 heading
        return first_line[len(PARENT_HEADING):].strip()  # drop the marker, keep the title
    return ""  # intro text without a heading is not a section


class PolicyLookup:
    """Answers 'which sections does this file have?' and 'what does this section say?' from the parsed docs."""

    def __init__(self, store: ParentStore) -> None:
        # Keep only real sections: intro text with no heading cannot be named by the model.
        self._sections = [p for p in store.parents if section_title(p)]
        self._sources = sorted({p.source for p in self._sections})  # the only file names the tools accept

    def list_sections(self, source: str) -> ToolOutcome:
        """Return the section titles of one file, or an error text if the file is unknown."""
        if source not in self._sources:  # refuse anything outside the docs folder
            return ToolOutcome(text=self._unknown_source(source))
        titles = [section_title(p) for p in self._sections if p.source == source]
        return ToolOutcome(text=f"Sections in {source}: " + ", ".join(titles))

    def get_section(self, source: str, section: str) -> ToolOutcome:
        """Return one section's full text as evidence, or an error text if it does not match."""
        if source not in self._sources:
            return ToolOutcome(text=self._unknown_source(source))
        wanted = section.strip().lower()  # titles match regardless of case or stray spaces
        for parent in self._sections:
            title = section_title(parent)
            if parent.source == source and title.lower() == wanted:
                chunk = RetrievedChunk(
                    chunk_id=parent.parent_id,  # e.g. "leave_policy.md#1"
                    text=parent.text,  # the whole section, heading included
                    source=parent.source,
                    title=parent.title,
                    section=title,  # the citation label uses this
                    score=1.0,  # fetched by name, not ranked, so full confidence
                    found_by=("policy_tool",),  # records where the passage came from
                )
                return ToolOutcome(text=parent.text, passages=(chunk,))
        return ToolOutcome(
            text=f"No section named '{section}' in {source}. Call list_policy_sections first to get the exact titles."
        )

    def _unknown_source(self, source: str) -> str:
        """Error text that names the files the model may use."""
        return f"Unknown policy file '{source}'. Available files: {', '.join(self._sources)}."


@lru_cache  # read the docs folder once per process
def get_policy_lookup() -> PolicyLookup:
    """App-wide lookup over the docs folder configured in settings."""
    return PolicyLookup(ParentStore.from_dir(get_settings().docs_dir))