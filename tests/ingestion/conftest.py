"""Fixtures shared by all ingestion tests (pytest loads conftest.py automatically)."""
from pathlib import Path

import pytest

SAMPLE = """# Leave Policy

Intro paragraph about leave.

## Sick Leave

Employees receive 12 days of paid sick leave per year.

## Earned Leave

""" + ("Earned leave sentence number filler. " * 40)   # long section -> forces size split


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    (tmp_path / "leave.md").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored: not markdown", encoding="utf-8")
    return tmp_path