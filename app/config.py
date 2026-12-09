"""All app settings in one place, loaded from .env and validated at startup."""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent   # project root folder
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    groq_api_key: SecretStr                          # required: no default
    groq_model: str = "openai/gpt-oss-120b"
    log_level: str = "INFO"
    docs_dir: Path = BASE_DIR / "docs"
    chroma_dir: Path = BASE_DIR / "chroma_db"


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Build Settings from env vars + an optional .env file.

    env_file=None -> ignore .env completely (used by tests).
    Pylance can't see that BaseSettings fills fields from the environment,
    so we silence that one false warning here, in a single place.
    """
    return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it everywhere."""
    return load_settings()


if __name__ == "__main__":
    s = get_settings()
    print("Model    :", s.groq_model)
    print("Docs dir :", s.docs_dir)
    print("API key  :", s.groq_api_key)