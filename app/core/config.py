"""All app settings in one place, loaded from .env and validated at startup."""
from functools import lru_cache   # cache get_settings() so .env is read once per process
from pathlib import Path          # OS-independent file paths (Windows \ vs Linux /)
from typing import Literal        # restrict a setting to a fixed set of string values

from pydantic import SecretStr    # hides the API key in logs, repr() and error messages
from pydantic_settings import BaseSettings, SettingsConfigDict   # BaseSettings: fills fields from
                                                                 # env vars/.env; SettingsConfigDict:
                                                                 # configures that loading

# app/core/config.py -> parents[0]=core, [1]=app, [2]=project root
BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    # ---- LLM (Step 2) ----
    groq_api_key: SecretStr                          # required: no default -> fail fast if missing
    groq_model: str = "openai/gpt-oss-120b"

    # ---- App ----
    log_level: str = "INFO"

    # ---- Documents & chunking (Step 4) ----
    docs_dir: Path = BASE_DIR / "docs"
    chunk_size: int = 500                            # max characters per chunk
    chunk_overlap: int = 50                          # characters shared by neighbouring chunks

    # ---- Embeddings (Step 5) ----
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"

    # ---- Vector store (Step 6) ----
    chroma_dir: Path = BASE_DIR / "chroma_db"
    chroma_collection: str = "hr_policies"

    # ---- Retrieval (Steps 7 & 9) ----
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"   # default: best of both
    retrieval_min_score: float = 0.55                # cosine cut-off for the vector retriever
    retrieval_top_k: int = 4                               # chunks returned per question                      # cosine cut-off for vector mode
    bm25_min_score: float = 0.0                            # BM25: drop chunks scoring <= this
                                                           # (0 = no shared words at all)
                                                           
        # ---- Hybrid (Step 10) ----
    hybrid_candidate_k: int = 10                     # results fetched from EACH retriever before fusion
    rrf_k: int = 60                                  # RRF smoothing constant (paper default)
    hybrid_vector_weight: float = 1.0                # vote weight of the vector ranking
    hybrid_bm25_weight: float = 1.0                  # vote weight of the BM25 ranking     
    
        # ---- Reranking (Step 11) ----
    rerank_enabled: bool = True                      # wrap the retriever with a cross-encoder
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # ~90 MB, CPU-friendly
    rerank_candidate_k: int = 10                     # candidates the reranker re-scores
    rerank_min_score: float = 0.0                    # drop chunks below this relevance (0..1);
                                                     # 0.0 = keep all until calibrated     
                                                     
        # ---- Contextual compression (Step 12) ----
    compression_enabled: bool = True                 # shorten chunks to their most relevant sentences
    compression_max_sentences: int = 2               # sentences kept per chunk (best-scored, original order)
    compression_min_score: float = 0.0               # also drop sentences below this relevance (0..1);
                                                     # 0.0 = keep the top N regardless (calibrate later)   
                                                     
       # ---- Query expansion (Step 15) ----
    query_expansion: Literal["none", "multi", "hyde"] = "none"   # extra LLM-written queries per question
    query_expansion_count: int = 3                               # paraphrases for multi (ignored by hyde)     
    
        # ---- Parent-child retrieval (Step 16) ----
    parent_child_enabled: bool = True     # swap each matched chunk for the whole section it belongs to
    parent_max_chars: int = 2000          # cap on parent text sent onward, to protect the context budget  
    
        # ---- Step 20: Redis answer cache ----
    cache_enabled: bool = True                         # switch the cache off without a code change
    redis_url: str = "redis://localhost:6379/0"        # if this ever includes a password, make it a SecretStr
    cache_ttl_seconds: int = 3600                      # how long a grounded answer stays cached                                                                                                                                     

    # ---- RAG (Step 8) ----
    max_context_chars: int = 4000                          # excerpt characters sent to the LLM
    
    otel_enabled: bool = True  # switch tracing on or off without code changes
    otel_exporter: Literal["console", "none"] = "console"  # "console" prints spans; "none" records them without exporting
    otel_service_name: str = "hr-policy-assistant"  # shown as service.name on every span


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Build Settings from env vars + optional .env (env_file=None -> ignore .env)."""
    return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it everywhere."""
    return load_settings()


if __name__ == "__main__":                            # python -m app.core.config
    s = get_settings()
    print("Model          :", s.groq_model)
    print("Retrieval mode :", s.retrieval_mode)
    print("Docs dir       :", s.docs_dir)
    print("API key        :", s.groq_api_key)