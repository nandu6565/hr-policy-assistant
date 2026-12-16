"""Query expansion: search several versions of the question (multi-query or HyDE) and fuse the results."""
from app.retrieval.expand.expanders import (
    HydeExpander,            # asks the LLM for one hypothetical policy passage
    ParaphraseExpander,      # asks the LLM for several paraphrases
    QueryExpander,           # protocol: expand(question) -> extra queries
    build_expander,          # factory: "none" / "multi" / "hyde" -> expander or None
)
from app.retrieval.expand.fusion import fuse_query_results   # merges rankings from several queries
from app.retrieval.expand.retriever import ExpandingRetriever  # the retriever wrapper

__all__ = [
    "ExpandingRetriever", "QueryExpander", "ParaphraseExpander", "HydeExpander",
    "build_expander", "fuse_query_results",
]