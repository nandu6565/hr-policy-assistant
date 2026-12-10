import pytest

from app.core.config import BASE_DIR
from app.ingestion import load_documents


def test_load_skips_empty_and_non_markdown(docs_dir):
    docs = load_documents(docs_dir)
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "leave.md"}


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "does_not_exist")


def test_folder_without_markdown_raises(tmp_path):
    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_real_policy_docs_load():
    docs = load_documents(BASE_DIR / "docs")
    assert {d.metadata["source"] for d in docs} == {
        "leave_policy.md", "work_from_home.md", "travel_reimbursement.md",
        "it_security.md", "code_of_conduct.md",
    }