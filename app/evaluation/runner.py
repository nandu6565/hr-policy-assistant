"""Run a retrieval function over labelled questions and aggregate the metrics into one report."""
from collections.abc import Callable, Iterable, Sequence   # types for the retrieval function and inputs
from dataclasses import dataclass                          # immutable result records

from app.evaluation.dataset import EvalCase                # the labelled question type
from app.evaluation.metrics import distinct_sections, ndcg_at_k, recall_at_k, reciprocal_rank   # the metric functions
from app.retrieval.schemas import RetrievedChunk           # what the retriever returns

# A retrieval function: (question, depth) -> chunks. In the CLI this wraps the production retriever.
RetrieveFn = Callable[[str, int], list[RetrievedChunk]]


@dataclass(frozen=True)
class CaseResult:
    """Scores for one in-scope question."""

    question: str                                          # the question text
    relevant: tuple[str, ...]                              # the correct sections
    ranked: tuple[str, ...]                                # the distinct sections returned, best first
    recall: dict[int, float]                               # recall@k for each cut-off
    reciprocal_rank: float                                 # 1 / rank of the first correct section
    ndcg: dict[int, float]                                 # nDCG@k for each cut-off


def _mean(values: Iterable[float]) -> float:
    """Average a sequence; an empty sequence gives 0.0 rather than an error."""
    items = list(values)
    return sum(items) / len(items) if items else 0.0


@dataclass(frozen=True)
class EvalReport:
    """Everything one evaluation run produced."""

    ks: tuple[int, ...]                                    # the cut-offs that were scored
    cases: tuple[CaseResult, ...]                          # one result per in-scope question
    out_of_scope: int                                      # how many out-of-scope questions were asked
    # (question, top distinct sections) for each out-of-scope question that still got chunks back
    out_of_scope_hits: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def out_of_scope_returned(self) -> int:
        """How many out-of-scope questions still got chunks back."""
        return len(self.out_of_scope_hits)

    def mean_recall(self, k: int) -> float:
        """Average recall@k over the in-scope questions."""
        return _mean(case.recall[k] for case in self.cases)

    def mean_ndcg(self, k: int) -> float:
        """Average nDCG@k over the in-scope questions."""
        return _mean(case.ndcg[k] for case in self.cases)

    def mean_reciprocal_rank(self) -> float:
        """Mean reciprocal rank (MRR) over the in-scope questions."""
        return _mean(case.reciprocal_rank for case in self.cases)

def evaluate(retrieve: RetrieveFn, cases: Sequence[EvalCase], ks: Sequence[int]) -> EvalReport:
    """Score every question. The retriever is asked for the largest cut-off once, and each k is scored from that list."""
    if not ks or min(ks) < 1:
        raise ValueError("ks must be non-empty and every value must be >= 1")
    ordered_ks = tuple(sorted(set(ks)))                    # unique, ascending
    depth = max(ordered_ks)                                # one retrieval call per question covers every k

    results: list[CaseResult] = []
    out_of_scope = 0
    out_of_scope_hits: list[tuple[str, tuple[str, ...]]] = []   # out-of-scope questions that got chunks back

    for case in cases:
        chunks = retrieve(case.question, depth)            # the live retriever (or a fake, in tests)

        if not case.relevant:                              # out-of-scope: nothing correct to score against
            out_of_scope += 1
            if chunks:
                # Keep the question and the first few sections it matched, so the CLI can show what leaked through.
                out_of_scope_hits.append((case.question, tuple(distinct_sections(chunks)[:3])))
            continue

        ranked = distinct_sections(chunks)                 # collapse chunks into distinct sections
        relevant = set(case.relevant)
        results.append(CaseResult(
            question=case.question,
            relevant=case.relevant,
            ranked=tuple(ranked),
            recall={k: recall_at_k(ranked, relevant, k) for k in ordered_ks},
            reciprocal_rank=reciprocal_rank(ranked, relevant),
            ndcg={k: ndcg_at_k(ranked, relevant, k) for k in ordered_ks},
        ))

    return EvalReport(
        ks=ordered_ks,
        cases=tuple(results),
        out_of_scope=out_of_scope,
        out_of_scope_hits=tuple(out_of_scope_hits),
    )
    """Score every question. The retriever is asked for the largest cut-off once, and each k is scored from that list."""
    if not ks or min(ks) < 1:
        raise ValueError("ks must be non-empty and every value must be >= 1")
    ordered_ks = tuple(sorted(set(ks)))                    # unique, ascending
    depth = max(ordered_ks)                                # one retrieval call per question covers every k

    results: list[CaseResult] = []
    out_of_scope = 0
    out_of_scope_returned = 0

    for case in cases:
        chunks = retrieve(case.question, depth)            # the live retriever (or a fake, in tests)

        if not case.relevant:                              # out-of-scope: nothing correct to score against
            out_of_scope += 1
            if chunks:
                out_of_scope_returned += 1                 # retrieval returned something for an unanswerable question
            continue

        ranked = distinct_sections(chunks)                 # collapse chunks into distinct sections
        relevant = set(case.relevant)
        results.append(CaseResult(
            question=case.question,
            relevant=case.relevant,
            ranked=tuple(ranked),
            recall={k: recall_at_k(ranked, relevant, k) for k in ordered_ks},
            reciprocal_rank=reciprocal_rank(ranked, relevant),
            ndcg={k: ndcg_at_k(ranked, relevant, k) for k in ordered_ks},
        ))

    return EvalReport(
        ks=ordered_ks,
        cases=tuple(results),
        out_of_scope=out_of_scope,
        out_of_scope_returned=out_of_scope_returned,
    )