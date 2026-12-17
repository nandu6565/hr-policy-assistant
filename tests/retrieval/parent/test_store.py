"""Tests for splitting documents into sections and matching child chunks to them (no models)."""
from app.core import get_settings                                        # the real docs folder
from app.retrieval.parent import Parent, ParentStore                     # classes under test
from app.retrieval.parent.store import split_into_parents                # pure splitter under test

# A small document shaped like the real policies: a title, an intro, and two ## sections.
DOC = """# Leave Policy

Intro line about leave.

## Sick Leave
Employees receive 12 days of paid sick leave per year.

## Casual Leave
Employees receive 12 days of casual leave.
"""


def test_splits_on_level_two_headings():
    parents = split_into_parents("leave.md", DOC, default_title="Leave")
    assert len(parents) == 3                              # intro, sick, casual
    assert parents[0].title == "Leave Policy"             # the "# " line becomes the title
    assert "Intro line" in parents[0].text                # text before the first heading is kept
    assert parents[1].text.startswith("## Sick Leave")    # each section keeps its heading


def test_parent_ids_are_unique_and_numbered():
    parents = split_into_parents("leave.md", DOC, default_title="Leave")
    assert [p.parent_id for p in parents] == ["leave.md#0", "leave.md#1", "leave.md#2"]


def test_find_returns_the_section_containing_the_child():
    store = ParentStore(split_into_parents("leave.md", DOC, default_title="Leave"))
    found = store.find("Employees receive 12 days of paid sick leave per year.")
    assert found is not None and found.parent_id == "leave.md#1"   # the sick leave section


def test_find_ignores_case_and_whitespace():
    store = ParentStore(split_into_parents("leave.md", DOC, default_title="Leave"))
    found = store.find("employees   RECEIVE 12 days of paid\nsick leave per year.")
    assert found is not None and found.parent_id == "leave.md#1"


def test_find_returns_none_for_text_spanning_two_sections():
    store = ParentStore(split_into_parents("leave.md", DOC, default_title="Leave"))
    spanning = "per year.\n\n## Casual Leave\nEmployees receive 12 days of casual"   # crosses a boundary
    assert store.find(spanning) is None                   # the child keeps its own text


def test_find_ignores_very_short_text():
    store = ParentStore(split_into_parents("leave.md", DOC, default_title="Leave"))
    assert store.find("Yes.") is None                     # too generic to identify a section


def test_from_dir_loads_every_markdown_file(tmp_path):
    (tmp_path / "leave_policy.md").write_text(DOC, encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")   # not markdown: skipped
    store = ParentStore.from_dir(tmp_path)
    assert len(store.parents) == 3
    assert all(p.source == "leave_policy.md" for p in store.parents)


def test_real_docs_folder_produces_parents():
    store = ParentStore.from_dir(get_settings().docs_dir)   # the five real policy files
    assert len(store.parents) >= 5                          # at least one section per file
    assert all(isinstance(p, Parent) and p.text for p in store.parents)