"""Policy lookup: lists sections, returns section text as evidence, and refuses unknown files or titles."""
import pytest  # fixtures

from app.retrieval.parent.store import ParentStore  # loads the markdown into sections
from app.tools.policy_lookup import PolicyLookup  # class under test


@pytest.fixture
def lookup(tmp_path) -> PolicyLookup:
    """A one-file docs folder with two sections, built in a temporary directory."""
    (tmp_path / "leave_policy.md").write_text(
        "# Leave Policy\n\n"
        "## Sick Leave\n\nEmployees receive 12 days of paid sick leave per year.\n\n"
        "## Annual Leave\n\nEmployees receive 20 days of paid annual leave.\n",
        encoding="utf-8",
    )
    return PolicyLookup(ParentStore.from_dir(tmp_path))


def test_lists_the_section_titles_of_a_file(lookup: PolicyLookup) -> None:
    text = lookup.list_sections("leave_policy.md").text
    assert "Sick Leave" in text and "Annual Leave" in text  # both headings are listed


def test_fetching_a_section_returns_its_text_as_evidence(lookup: PolicyLookup) -> None:
    outcome = lookup.get_section("leave_policy.md", "sick leave")  # case-insensitive match
    assert "12 days of paid sick leave" in outcome.text
    assert len(outcome.passages) == 1  # exactly one passage becomes evidence
    assert outcome.passages[0].section == "Sick Leave"  # the citation label uses the real title


def test_unknown_file_is_refused_without_evidence(lookup: PolicyLookup) -> None:
    outcome = lookup.get_section("salaries.md", "Sick Leave")
    assert "Unknown policy file" in outcome.text
    assert outcome.passages == ()  # nothing from an unknown file can be cited


def test_unknown_section_is_refused_without_evidence(lookup: PolicyLookup) -> None:
    outcome = lookup.get_section("leave_policy.md", "Parental Leave")
    assert "No section named" in outcome.text
    assert outcome.passages == ()