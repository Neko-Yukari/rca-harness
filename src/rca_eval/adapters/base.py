"""Abstract benchmark adapter contract, in-memory fixture adapter, and stratified splitting."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from rca_eval.schema import RCACase

METRIC_COLUMNS = ["timestamp", "component", "kpi", "value"]
LOG_COLUMNS = ["timestamp", "component", "level", "message"]
TRACE_COLUMNS = [
    "timestamp",
    "trace_id",
    "span_id",
    "parent_span_id",
    "caller",
    "callee",
    "duration_ms",
    "is_error",
    "status_code",
    "operation",
]


def empty_metrics_df() -> pd.DataFrame:
    return pd.DataFrame(columns=METRIC_COLUMNS)


def empty_logs_df() -> pd.DataFrame:
    return pd.DataFrame(columns=LOG_COLUMNS)


def empty_traces_df() -> pd.DataFrame:
    return pd.DataFrame(columns=TRACE_COLUMNS)


def build_component_index(
    df: pd.DataFrame, col: str = "component"
) -> dict[str, pd.DataFrame]:
    """One-time O(N) partition into ``{component_lower: sub_df}`` for O(1) lookups."""
    if df.empty or col not in df.columns:
        return {}
    keys = df[col].astype(str).str.lower()
    return {str(comp_low): grp for comp_low, grp in df.groupby(keys, sort=False)}


def build_trace_component_index(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One-time O(N) index mapping each lowercased caller/callee name to its trace slice."""
    if df.empty:
        return {}
    caller_groups = df.groupby(df["caller"].astype(str).str.lower(), sort=False).indices
    callee_groups = df.groupby(df["callee"].astype(str).str.lower(), sort=False).indices
    all_comps = set(caller_groups.keys()) | set(callee_groups.keys())
    index: dict[str, pd.DataFrame] = {}
    for comp in all_comps:
        c1 = caller_groups.get(comp)
        c2 = callee_groups.get(comp)
        if c1 is not None and c2 is not None:
            pos = np.union1d(c1, c2)
        elif c1 is not None:
            pos = c1
        else:
            pos = c2
        index[str(comp)] = df.iloc[pos]
    return index


def slice_by_time(
    df: pd.DataFrame, start_time: Optional[float], end_time: Optional[float]
) -> pd.DataFrame:
    """Fast NumPy timestamp window slice without re-allocating string columns."""
    if df.empty:
        return df
    if start_time is None and end_time is None:
        return df.copy()
    ts = df["timestamp"].to_numpy(dtype="float64", copy=False)
    mask = np.ones(len(ts), dtype=bool)
    if start_time is not None:
        mask &= ts >= start_time
    if end_time is not None:
        mask &= ts <= end_time
    return df.iloc[np.flatnonzero(mask)].copy()


class BaseBenchmarkAdapter(ABC):
    """Unified read-only telemetry and case interface shared by all benchmarks."""

    benchmark_name: str = "generic"

    @abstractmethod
    def list_cases(self) -> list[RCACase]:
        """Return all incident cases exposed by this adapter."""

    def get_case(self, case_id: str) -> RCACase:
        """Retrieve a single case by case_id."""
        for case in self.list_cases():
            if case.case_id == case_id:
                return case
        raise KeyError(f"Case {case_id!r} not found in {self.benchmark_name} adapter.")

    @abstractmethod
    def load_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> pd.DataFrame:
        """Return metrics DataFrame with columns: timestamp, component, kpi, value."""

    def load_baseline_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return full-day or pre-injection baseline metrics for Z-score normalization."""
        return self.load_metrics(case, component=component, start_time=None, end_time=None)

    @abstractmethod
    def load_logs(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        """Return logs DataFrame (timestamp, component, level, message), or None if modality absent."""

    @abstractmethod
    def load_traces(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        """Return traces DataFrame, or None if trace modality is absent."""

    @abstractmethod
    def load_topology(self, case: RCACase) -> dict[str, Any]:
        """Return component hierarchy, call edges, and available telemetry modalities."""

    def all_known_component_names(self, case: RCACase) -> list[str]:
        """Collect every real component/service/pod/node name for a case (used for anonymization)."""
        names: set[str] = set(case.candidate_components)
        topo = self.load_topology(case)
        names.update(str(c) for c in topo.get("components", []) if c)
        for edge in topo.get("edges", []):
            if edge.get("source"):
                names.add(str(edge["source"]))
            if edge.get("target"):
                names.add(str(edge["target"]))
        hier = topo.get("hierarchy", {})
        for key in ("nodes", "pods", "services"):
            names.update(str(x) for x in hier.get(key, []) if x)
        for mapping_key in ("pod_to_service", "pod_to_node"):
            for k, v in hier.get(mapping_key, {}).items():
                if k:
                    names.add(str(k))
                if v:
                    names.add(str(v))
        for item in case.ground_truth:
            if item.component:
                names.add(item.component)
        if case.causal_graph is not None:
            names.update(case.causal_graph.nodes)
            names.update(case.causal_graph.alarm_nodes)
        return sorted(names)


class InMemoryAdapter(BaseBenchmarkAdapter):
    """Lightweight in-memory adapter useful for unit tests, synthetic demos, and offline replays."""

    def __init__(
        self,
        cases: Sequence[RCACase],
        *,
        metrics_by_case: Optional[dict[str, pd.DataFrame]] = None,
        baseline_metrics_by_case: Optional[dict[str, pd.DataFrame]] = None,
        logs_by_case: Optional[dict[str, Optional[pd.DataFrame]]] = None,
        traces_by_case: Optional[dict[str, Optional[pd.DataFrame]]] = None,
        topology_by_case: Optional[dict[str, dict[str, Any]]] = None,
        benchmark_name: str = "synthetic",
    ) -> None:
        self.benchmark_name = benchmark_name
        self._cases = list(cases)
        self._case_map = {c.case_id: c for c in self._cases}
        self._metrics = metrics_by_case or {}
        self._baseline = baseline_metrics_by_case or {}
        self._logs = logs_by_case or {}
        self._traces = traces_by_case or {}
        self._topology = topology_by_case or {}

    def list_cases(self) -> list[RCACase]:
        return list(self._cases)

    def get_case(self, case_id: str) -> RCACase:
        if case_id not in self._case_map:
            raise KeyError(f"Unknown case_id: {case_id}")
        return self._case_map[case_id]

    @staticmethod
    def _filter_df(
        df: pd.DataFrame,
        component: Optional[str],
        start_time: Optional[float],
        end_time: Optional[float],
        component_cols: tuple[str, ...] = ("component",),
    ) -> pd.DataFrame:
        out = df
        if start_time is not None and "timestamp" in out.columns:
            out = out[out["timestamp"] >= start_time]
        if end_time is not None and "timestamp" in out.columns:
            out = out[out["timestamp"] <= end_time]
        if component is not None and len(out) > 0:
            mask = pd.Series(False, index=out.index)
            comp_low = component.lower()
            for col in component_cols:
                if col in out.columns:
                    mask |= out[col].astype(str).str.lower() == comp_low
            out = out[mask]
        return out.copy()

    def load_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> pd.DataFrame:
        df = self._metrics.get(case.case_id, empty_metrics_df())
        return self._filter_df(df, component, start_time, end_time)

    def load_baseline_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
    ) -> pd.DataFrame:
        df = self._baseline.get(
            case.case_id, self._metrics.get(case.case_id, empty_metrics_df())
        )
        return self._filter_df(df, component, None, None)

    def load_logs(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        if "logs" not in case.available_modalities:
            return None
        if case.case_id in self._logs and self._logs[case.case_id] is None:
            return None
        df = self._logs.get(case.case_id, empty_logs_df())
        return self._filter_df(df, component, start_time, end_time)

    def load_traces(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        if "traces" not in case.available_modalities:
            return None
        if case.case_id in self._traces and self._traces[case.case_id] is None:
            return None
        df = self._traces.get(case.case_id, empty_traces_df())
        return self._filter_df(
            df, component, start_time, end_time, component_cols=("caller", "callee")
        )

    def load_topology(self, case: RCACase) -> dict[str, Any]:
        if case.case_id in self._topology:
            topo = dict(self._topology[case.case_id])
            topo.setdefault("modalities", list(case.available_modalities))
            return topo
        return {
            "components": list(case.candidate_components),
            "hierarchy": {"services": list(case.candidate_components)},
            "edges": [],
            "modalities": list(case.available_modalities),
        }


def stratified_split_cases(
    cases: Sequence[RCACase],
    *,
    train_ratio: float = 0.7,
    seed: int = 42,
    stratify_by: str = "reason",
) -> tuple[list[RCACase], list[RCACase]]:
    """Deterministic stratified train/test split preserving rare fault categories."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    groups: dict[str, list[RCACase]] = defaultdict(list)
    for case in cases:
        if case.ground_truth:
            first = case.ground_truth[0]
            if stratify_by == "reason" and first.reason:
                key = first.reason
            elif stratify_by == "component" and first.component:
                key = first.component
            else:
                key = first.reason or first.component or "unknown"
        else:
            key = "unknown"
        groups[key].append(case)

    rng = random.Random(seed)
    train_cases: list[RCACase] = []
    test_cases: list[RCACase] = []

    for key in sorted(groups.keys()):
        bucket = sorted(groups[key], key=lambda c: c.case_id)
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 1:
            train_cases.extend(bucket)
            continue
        n_train = max(1, min(n - 1, int(round(n * train_ratio))))
        train_cases.extend(bucket[:n_train])
        test_cases.extend(bucket[n_train:])

    train_cases.sort(key=lambda c: c.case_id)
    test_cases.sort(key=lambda c: c.case_id)
    return train_cases, test_cases
