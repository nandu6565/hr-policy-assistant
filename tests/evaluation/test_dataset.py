"""Tests for loading and checking the labelled questions (no models; the real-file test reads the docs)."""
import pytest                                            # raises() for the error cases

from app.core import BASE_DIR, get_settings              # project root and the real docs folder
from app.evaluation.dataset import EvalCase, known_section_names, load_dataset, unknown_sections   # code under test
from app.retrieval.parent import Parent, ParentStore     # to build parents for the name checks


def write(tmp_path, lines):
    """Write the given lines to a temporary JSONL file and return its path."""
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_load_strips_lowercases_and_skips_blank_lines(tmp_path):
    path = write(tmp_path, [
        '{"question": " Is AC 2-tier allowed? ", "relevant_sections": ["Flights and Trains"]}',
        "",                                              # a blank line between entries is allowed
        '{"question": "Hi there", "relevant_sections": []}',
    ])
    assert load_dataset(path) == [
        EvalCase(question="Is AC 2-tier allowed?", relevant=("flights and trains",)),
        EvalCase(question="Hi there", relevant=()),      # empty list: an out-of-scope question
    ]


def test_blank_question_is_rejected(tmp_path):
    path = write(tmp_path, ['{"question": "   ", "relevant_sections": ["Hotels"]}'])
    with pytest.raises(ValueError):
        load_dataset(path)


def test_duplicate_question_is_rejected_ignoring_case(tmp_path):
    path = write(tmp_path, [
        '{"question": "Hotels?", "relevant_sections": ["Hotels"]}',
        '{"question": "hotels?", "relevant_sections": ["Hotels"]}',
    ])
    with pytest.raises(ValueError):
        load_dataset(path)


def test_unknown_sections_are_reported():
    cases = [EvalCase(question="q", relevant=("hotels", "made up"))]
    assert unknown_sections(cases, known={"hotels"}) == [("q", "made up")]


def test_known_section_names_reads_level_two_headings():
    parents = [
        Parent(parent_id="x#0", source="x.md", title="X", text="# X\n\nIntro text"),   # no ## heading: ignored
        Parent(parent_id="x#1", source="x.md", title="X", text="## Sick Leave\nBody"),
    ]
    assert known_section_names(parents) == {"sick leave"}


def test_real_dataset_matches_the_docs():
    # Every section named in the labelled file must exist as a heading in the real policy docs.
    known = known_section_names(ParentStore.from_dir(get_settings().docs_dir).parents)
    cases = load_dataset(BASE_DIR / "eval" / "policy_questions.jsonl")
    assert unknown_sections(cases, known) == []