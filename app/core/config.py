"""All app settings in one place, loaded from .env and validated at startup."""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# app/core/config.py -> parents[0]=core, [1]=app, [2]=project root
BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    groq_api_key: SecretStr                          # required: no default
    groq_model: str = "openai/gpt-oss-120b"
    log_level: str = "INFO"
    docs_dir: Path = BASE_DIR / "docs"
    chroma_dir: Path = BASE_DIR / "chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding_model: str = "BAAI/bge-small-en-v1.5"   # 384-dim, retrieval-tuned
    embedding_device: str = "cpu"                      # "cuda" if you have an NVIDIA GPU
    chroma_collection: str = "hr_policies"     # one collection = one index
    retrieval_top_k: int = 4            # chunks returned per question
    retrieval_min_score: float = 0.5    # cosine similarity cut-off (calibrate below)
    max_context_chars: int = 4000      # max excerpt characters sent to the LLM per question


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Build Settings from env vars + optional .env (env_file=None -> ignore .env)."""
    return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it everywhere."""
    return load_settings()


if __name__ == "__main__":                            # python -m app.core.config
    s = get_settings()
    print("Model    :", s.groq_model)
    print("Docs dir :", s.docs_dir)
    print("API key  :", s.groq_api_key)