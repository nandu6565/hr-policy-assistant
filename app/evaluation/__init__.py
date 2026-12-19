"""Evaluation: score the live retrieval configuration against labelled questions (Recall@k, MRR, nDCG)."""
from app.evaluation.dataset import EvalCase, known_section_names, load_dataset, unknown_sections   # labelled data
from app.evaluation.metrics import distinct_sections, ndcg_at_k, recall_at_k, reciprocal_rank     # metric functions
from app.evaluation.runner import CaseResult, EvalReport, evaluate                                # runner and results

__all__ = [
    "CaseResult", "EvalCase", "EvalReport", "distinct_sections", "evaluate",
    "known_section_names", "load_dataset", "ndcg_at_k", "recall_at_k",
    "reciprocal_rank", "unknown_sections",
]