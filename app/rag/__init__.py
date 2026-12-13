"""RAG package: answer questions from retrieved policy excerpts, with citations.

Other modules import only from here, e.g.:
    from app.rag import get_rag_pipeline
"""
from app.rag.factory import get_rag_pipeline      # cached, fully wired pipeline (used by the API)
from app.rag.pipeline import RagPipeline          # the class itself (for type hints / tests)
from app.rag.prompts import NOT_FOUND_MESSAGE     # standard refusal text (UI/tests compare to it)
from app.rag.schemas import Citation, RagAnswer   # result types returned by the pipeline

# Names that make up this package's public API.
__all__ = ["RagPipeline", "get_rag_pipeline", "RagAnswer", "Citation", "NOT_FOUND_MESSAGE"]