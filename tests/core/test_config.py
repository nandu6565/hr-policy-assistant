import pytest
from pydantic import ValidationError

from app.core.config import BASE_DIR, load_settings


def test_base_dir_is_project_root():
    """Guards the parents[2] path: breaks if config.py moves again."""
    assert (BASE_DIR / "app").is_dir()
    assert (BASE_DIR / "docs").is_dir()


def test_key_loaded_and_hidden(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    s = load_settings(env_file=None)
    assert s.groq_api_key.get_secret_value() == "gsk_test_123"
    assert "gsk_test_123" not in repr(s)


def test_missing_key_fails_fast(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_default_paths_inside_project(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    s = load_settings(env_file=None)
    assert s.docs_dir == BASE_DIR / "docs"