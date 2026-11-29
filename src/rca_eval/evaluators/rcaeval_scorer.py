"""Official RCAEval scorer computing AC@1 (Top-1), AC@3, AC@5, and Avg@5."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

_METRIC_SUFFIX_RE = re.compile(
    r"_(cpu|mem|memory|disk|diskio|latency|lat|delay|loss|socket|error|err|workload).*$",
    re.IGNORECASE,
)


def normalize_rcaeval_service(name: str, *, strip_metric_suffix: bool = True) -> str:
    """Normalize an RCAEval service name (optionally stripping ``_cpu``/``_mem`` indicator suffix)."""
    s = str(name or "").strip().lower()
    if strip_metric_suffix:
        s = _METRIC_SUFFIX_RE.sub("", s)
    return s.strip()


@dataclass
class RCAEvalSingleResult:
    ground_truth: str
    ranked_predictions: list[str]
    rank: Optional[int]  # 1-indexed rank if hit, else None
    ac_at_1: float
    ac_at_3: float
    ac_at_5: float
    avg_at_5: float


@dataclass
class RCAEvalDatasetResult:
    total: int
    ac_at_1: float
    ac_at_3: float
    ac_at_5: float
    avg_at_5: float
    by_fault_type: dict[str, dict[str, float]] = field(default_factory=dict)
    per_case: list[RCAEvalSingleResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "ac_at_1": round(self.ac_at_1, 6),
            "ac_at_3": round(self.ac_at_3, 6),
            "ac_at_5": round(self.ac_at_5, 6),
            "avg_at_5": round(self.avg_at_5, 6),
            "by_fault_type": self.by_fault_type,
        }


def evaluate_rcaeval_single(
    ranked_predictions: Sequence[str],
    ground_truth_service: str,
    *,
    strip_metric_suffix: bool = True,
) -> RCAEvalSingleResult:
    """Score one RCAEval prediction ranking against the ground-truth service name."""
    gt = normalize_rcaeval_service(ground_truth_service, strip_metric_suffix=strip_metric_suffix)

    deduped: list[str] = []
    seen: set[str] = set()
    for pred in ranked_predictions:
        norm = normalize_rcaeval_service(pred, strip_metric_suffix=strip_metric_suffix)
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(norm)

    rank: Optional[int] = None
    if gt:
        for idx, cand in enumerate(deduped, start=1):
            if cand == gt:
                rank = idx
                break

    def hit_at(k: int) -> float:
        return 1.0 if (rank is not None and rank <= k) else 0.0

    ac1 = hit_at(1)
    ac3 = hit_at(3)
    ac5 = hit_at(5)
    avg5 = sum(hit_at(k) for k in range(1, 6)) / 5.0

    return RCAEvalSingleResult(
        ground_truth=gt,
        ranked_predictions=deduped,
        rank=rank,
        ac_at_1=ac1,
        ac_at_3=ac3,
        ac_at_5=ac5,
        avg_at_5=avg5,
    )


def evaluate_rcaeval_dataset(
    predictions: Sequence[Sequence[str]],
    ground_truths: Sequence[str],
    *,
    fault_types: Optional[Sequence[str]] = None,
    strip_metric_suffix: bool = True,
) -> RCAEvalDatasetResult:
    """Aggregate RCAEval AC@1, AC@3, AC@5, and Avg@5 across a dataset (with optional per-fault breakdown)."""
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground_truths."
        )
    if fault_types is not None and len(fault_types) != len(predictions):
        raise ValueError("fault_types length must match predictions length.")

    per_case = [
        evaluate_rcaeval_single(p, g, strip_metric_suffix=strip_metric_suffix)
        for p, g in zip(predictions, ground_truths)
    ]
    n = len(per_case)
    if n == 0:
        return RCAEvalDatasetResult(0, 0.0, 0.0, 0.0, 0.0)

    by_fault: dict[str, dict[str, float]] = {}
    if fault_types is not None:
        buckets: dict[str, list[RCAEvalSingleResult]] = defaultdict(list)
        for res, ft in zip(per_case, fault_types):
            buckets[str(ft or "unknown").lower()].append(res)
        for ft, items in sorted(buckets.items()):
            m = len(items)
            by_fault[ft] = {
                "total": m,
                "ac_at_1": round(sum(r.ac_at_1 for r in items) / m, 6),
                "ac_at_3": round(sum(r.ac_at_3 for r in items) / m, 6),
                "ac_at_5": round(sum(r.ac_at_5 for r in items) / m, 6),
                "avg_at_5": round(sum(r.avg_at_5 for r in items) / m, 6),
            }

    return RCAEvalDatasetResult(
        total=n,
        ac_at_1=sum(r.ac_at_1 for r in per_case) / n,
        ac_at_3=sum(r.ac_at_3 for r in per_case) / n,
        ac_at_5=sum(r.ac_at_5 for r in per_case) / n,
        avg_at_5=sum(r.avg_at_5 for r in per_case) / n,
        by_fault_type=by_fault,
        per_case=per_case,
    )
