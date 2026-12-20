"""Evaluation: score the live retrieval configuration against labelled questions (Recall@k, MRR, nDCG)."""
from __future__ import annotations                 # allow the type-only imports below to be written as plain names

import importlib                                   # load a submodule by its dotted name, only when a name is first used
from typing import TYPE_CHECKING, Any              # TYPE_CHECKING is False at runtime; Any types the lazy loader

if TYPE_CHECKING:
    # Type checkers (Pylance) read these real imports. At runtime this block never executes,
    # so importing app.evaluation no longer loads the retrieval stack or ChromaDB.
    from app.evaluation.dataset import EvalCase, known_section_names, load_dataset, unknown_sections   # labelled data
    from app.evaluation.metrics import distinct_sections, ndcg_at_k, recall_at_k, reciprocal_rank     # metric functions
    from app.evaluation.runner import CaseResult, EvalReport, evaluate                                # runner and results

# Maps each public name to the submodule that defines it.
_EXPORTS: dict[str, str] = {
    "EvalCase": "app.evaluation.dataset",
    "known_section_names": "app.evaluation.dataset",
    "load_dataset": "app.evaluation.dataset",
    "unknown_sections": "app.evaluation.dataset",
    "distinct_sections": "app.evaluation.metrics",
    "ndcg_at_k": "app.evaluation.metrics",
    "recall_at_k": "app.evaluation.metrics",
    "reciprocal_rank": "app.evaluation.metrics",
    "CaseResult": "app.evaluation.runner",
    "EvalReport": "app.evaluation.runner",
    "evaluate": "app.evaluation.runner",
}

__all__ = [
    "CaseResult", "EvalCase", "EvalReport", "distinct_sections", "evaluate",
    "known_section_names", "load_dataset", "ndcg_at_k", "recall_at_k",
    "reciprocal_rank", "unknown_sections",
]


def __getattr__(name: str) -> Any:
    """Called only when a name is not yet defined here: import its submodule and cache the result."""
    module_name = _EXPORTS.get(name)                    # look up which submodule defines this name
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")   # same error Python raises normally
    module = importlib.import_module(module_name)       # import the defining submodule now
    value = getattr(module, name)                       # fetch the name from that submodule
    globals()[name] = value                             # cache it so later lookups skip this function
    return value


def __dir__() -> list[str]:
    """Make tab-completion and dir() show the lazily loaded names too."""
    return sorted(set(globals()) | set(_EXPORTS))