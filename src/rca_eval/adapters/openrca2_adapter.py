"""OpenRCA 2.0 adapter supporting Parquet telemetry + PAVE verified causal graphs.

Uses DuckDB when installed for fast Parquet queries and falls back transparently to
PyArrow/Pandas so tests and lightweight local checks work even without DuckDB.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from rca_eval.adapters.base import (
    BaseBenchmarkAdapter,
    build_component_index,
    build_trace_component_index,
    empty_logs_df,
    empty_metrics_df,
    empty_traces_df,
    slice_by_time,
)
from rca_eval.schema import CausalGraph, RCACase, RootCauseItem
from rca_eval.timeutil import UTC8, format_timestamp, normalize_timestamp_series

try:
    import duckdb  # type: ignore

    _HAS_DUCKDB = True
except ImportError:  # pragma: no cover
    duckdb = None
    _HAS_DUCKDB = False


def _read_parquet_fast(path: Path) -> pd.DataFrame:
    if _HAS_DUCKDB:
        conn = duckdb.connect(":memory:")
        try:
            return conn.execute("SELECT * FROM read_parquet(?)", [str(path)]).df()
        finally:
            conn.close()
    return pd.read_parquet(path)


def _resolve_openrca2_node_service(
    raw_node: Any, comp_to_service: dict[str, str]
) -> str:
    """Resolve OpenRCA 2.0 causal_graph node entries (e.g., ``{"component": "service|profile"}``) to service name."""
    if isinstance(raw_node, dict):
        if raw_node.get("service"):
            return str(raw_node["service"]).strip()
        comp = str(
            raw_node.get("component") or raw_node.get("name") or raw_node.get("id") or ""
        ).strip()
    else:
        comp = str(raw_node or "").strip()
    if not comp:
        return ""
    if comp in comp_to_service:
        return str(comp_to_service[comp]).strip()
    # Strip OpenRCA 2.0 node-type prefixes like "service|profile", "pod|ts-seat-...", "span|..."
    if "|" in comp:
        return comp.split("|", 1)[1].strip()
    return comp


def _parse_causal_graph(raw_gt: dict[str, Any]) -> CausalGraph:
    """Extract PAVE-verified CausalGraph(nodes, edges, alarm_nodes) from OpenRCA 2.0 JSONs."""
    cg = raw_gt.get("causal_graph") or raw_gt.get("graph") or {}
    comp_to_svc: dict[str, str] = {}
    for mapping in (
        cg.get("component_to_service") if isinstance(cg, dict) else None,
        raw_gt.get("component_to_service"),
    ):
        if isinstance(mapping, dict):
            comp_to_svc.update({str(k): str(v) for k, v in mapping.items()})

    nodes: set[str] = set()
    edges: list[tuple[str, str]] = []
    alarm_nodes: list[str] = []

    raw_nodes = (
        (cg.get("nodes") if isinstance(cg, dict) else None)
        or raw_gt.get("causal_nodes")
        or []
    )
    for n in raw_nodes:
        resolved = _resolve_openrca2_node_service(n, comp_to_svc)
        if resolved:
            nodes.add(resolved)

    raw_edges = (
        (cg.get("edges") if isinstance(cg, dict) else None)
        or raw_gt.get("service_edges")
        or raw_gt.get("propagation")
        or raw_gt.get("causal_edges")
        or []
    )
    for e in raw_edges:
        if isinstance(e, dict):
            src_raw = e.get("from") or e.get("source") or e.get("src")
            dst_raw = e.get("to") or e.get("target") or e.get("dst")
            su = _resolve_openrca2_node_service(src_raw, comp_to_svc)
            sv = _resolve_openrca2_node_service(dst_raw, comp_to_svc)
            if su and sv:
                edges.append((su, sv))
                nodes.add(su)
                nodes.add(sv)
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            su = _resolve_openrca2_node_service(e[0], comp_to_svc)
            sv = _resolve_openrca2_node_service(e[1], comp_to_svc)
            if su and sv:
                edges.append((su, sv))
                nodes.add(su)
                nodes.add(sv)

    raw_alarms = (
        (cg.get("alarm_nodes") if isinstance(cg, dict) else None)
        or raw_gt.get("alarm_nodes")
        or []
    )
    for a in raw_alarms:
        resolved = _resolve_openrca2_node_service(a, comp_to_svc)
        if resolved:
            alarm_nodes.append(resolved)

    return CausalGraph(
        nodes=sorted(nodes),
        edges=edges,
        alarm_nodes=sorted(set(alarm_nodes)),
    )


class OpenRCA2Adapter(BaseBenchmarkAdapter):
    """Adapter for OpenRCA 2.0 (Parquet telemetry + PAVE step-wise causal graphs)."""

    benchmark_name = "openrca2"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        systems: Optional[list[str]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.systems = {s.lower() for s in systems} if systems else None
        self._cache_lock = threading.RLock()
        self._cases_cache: Optional[list[RCACase]] = None
        self._metrics_cache: dict[str, pd.DataFrame] = {}
        self._metrics_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._baseline_cache: dict[str, pd.DataFrame] = {}
        self._baseline_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._logs_cache: dict[str, pd.DataFrame] = {}
        self._logs_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._traces_cache: dict[str, pd.DataFrame] = {}
        self._traces_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._topology_cache: dict[str, dict[str, Any]] = {}

    def _discover_case_dirs(self) -> list[Path]:
        found: list[Path] = []
        for marker in (
            "label.json",
            "causal_graph.json",
            "ground_truth.json",
            "gt.json",
            "metadata.json",
        ):
            for fpath in sorted(self.root_dir.rglob(marker)):
                cdir = fpath.parent
                if cdir not in found:
                    found.append(cdir)
        return found

    def _load_gt_json(self, case_dir: Path) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for name in ("env.json", "injection.json", "metadata.json", "gt.json", "ground_truth.json", "label.json"):
            p = case_dir / name
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
        cg_path = case_dir / "causal_graph.json"
        if cg_path.exists():
            cg_data = json.loads(cg_path.read_text(encoding="utf-8"))
            if isinstance(cg_data, dict):
                if "nodes" in cg_data or "edges" in cg_data or "component_to_service" in cg_data:
                    merged["causal_graph"] = cg_data
                    if "root_causes" in cg_data and "root_causes" not in merged:
                        merged["root_causes"] = cg_data["root_causes"]
                else:
                    merged.update(cg_data)
        return merged

    def _load_parquet_pair(
        self, case_dir: Path, normal_name: str, abnormal_name: str, single_name: str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        norm_p = case_dir / normal_name
        abn_p = case_dir / abnormal_name
        single_p = case_dir / single_name
        norm_df = _read_parquet_fast(norm_p) if norm_p.exists() else pd.DataFrame()
        abn_df = _read_parquet_fast(abn_p) if abn_p.exists() else pd.DataFrame()
        if abn_df.empty and single_p.exists():
            abn_df = _read_parquet_fast(single_p)
        return norm_df, abn_df

    @staticmethod
    def _standardize_metrics(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return empty_metrics_df()
        ts_col = next((c for c in ("time", "timestamp", "ts") if c in raw.columns), None)
        comp_col = next(
            (c for c in ("service_name", "service", "component", "pod", "cmdb_id") if c in raw.columns),
            None,
        )
        kpi_col = next((c for c in ("metric", "kpi", "kpi_name", "name") if c in raw.columns), None)
        val_col = next((c for c in ("value", "val") if c in raw.columns), None)
        if not (ts_col and comp_col and kpi_col and val_col):
            return empty_metrics_df()
        out = pd.DataFrame(
            {
                "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                "component": raw[comp_col].astype(str),
                "kpi": raw[kpi_col].astype(str),
                "value": pd.to_numeric(raw[val_col], errors="coerce"),
            }
        ).dropna(subset=["value"])
        return out

    @staticmethod
    def _standardize_logs(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return empty_logs_df()
        ts_col = next((c for c in ("time", "timestamp", "ts") if c in raw.columns), None)
        comp_col = next(
            (c for c in ("service_name", "service", "component", "pod") if c in raw.columns),
            None,
        )
        msg_col = next(
            (c for c in ("body", "message", "log", "content", "value") if c in raw.columns),
            None,
        )
        lvl_col = next((c for c in ("severity_text", "severity", "level") if c in raw.columns), None)
        if not (ts_col and comp_col and msg_col):
            return empty_logs_df()
        return pd.DataFrame(
            {
                "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                "component": raw[comp_col].astype(str),
                "level": raw[lvl_col].astype(str) if lvl_col else "INFO",
                "message": raw[msg_col].astype(str),
            }
        )

    @staticmethod
    def _standardize_traces(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return empty_traces_df()
        ts_col = next((c for c in ("time", "start_time", "timestamp") if c in raw.columns), None)
        comp_col = next(
            (c for c in ("service_name", "service", "component") if c in raw.columns), None
        )
        if not (ts_col and comp_col):
            return empty_traces_df()
        span_col = next((c for c in ("span_id", "spanID") if c in raw.columns), None)
        parent_col = next((c for c in ("parent_span_id", "parentSpanID") if c in raw.columns), None)
        trace_col = next((c for c in ("trace_id", "traceID") if c in raw.columns), None)
        dur_col = next((c for c in ("duration_ms", "duration") if c in raw.columns), None)
        status_col = next(
            (c for c in ("attr.status_code", "status_code", "status") if c in raw.columns), None
        )
        op_col = next((c for c in ("span_name", "operation", "operation_name") if c in raw.columns), None)

        callee = raw[comp_col].astype(str)
        if "caller" in raw.columns:
            caller = raw["caller"].astype(str)
        elif span_col and parent_col:
            s_map = dict(zip(raw[span_col].astype(str), callee))
            caller = raw[parent_col].astype(str).map(s_map).fillna("entry")
        else:
            caller = pd.Series(["entry"] * len(raw))

        dur = pd.to_numeric(raw[dur_col], errors="coerce").fillna(0.0) if dur_col else pd.Series(0.0, index=raw.index)
        if len(dur) > 0 and float(dur.median()) > 1e4:
            dur = dur / 1000.0

        if status_col:
            st = raw[status_col].astype(str)
            is_err = st.str.upper().isin({"ERROR", "ERR", "STATUS_CODE_ERROR", "2"}) | (
                pd.to_numeric(raw[status_col], errors="coerce").fillna(0) >= 400
            )
        else:
            st = pd.Series(["OK"] * len(raw))
            is_err = pd.Series([False] * len(raw))

        return pd.DataFrame(
            {
                "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                "trace_id": raw[trace_col].astype(str) if trace_col else "",
                "span_id": raw[span_col].astype(str) if span_col else "",
                "parent_span_id": raw[parent_col].astype(str) if parent_col else "",
                "caller": caller,
                "callee": callee,
                "duration_ms": dur.astype("float64"),
                "is_error": is_err.astype(bool),
                "status_code": st,
                "operation": raw[op_col].astype(str) if op_col else "",
            }
        )

    def list_cases(self) -> list[RCACase]:
        if self._cases_cache is not None:
            return list(self._cases_cache)

        cases: list[RCACase] = []
        for idx, cdir in enumerate(self._discover_case_dirs()):
            gt = self._load_gt_json(cdir)
            system = str(gt.get("system") or cdir.parent.name or "OpenRCA2")
            if self.systems is not None and system.lower() not in self.systems:
                continue

            causal_graph = _parse_causal_graph(gt)
            comp_to_svc = (
                (gt.get("causal_graph") or {}).get("component_to_service", {})
                if isinstance(gt.get("causal_graph"), dict)
                else {}
            )
            raw_rcs = gt.get("faults") or gt.get("root_causes") or gt.get("ground_truth") or []
            gt_items: list[RootCauseItem] = []
            for rc in raw_rcs:
                if isinstance(rc, dict):
                    comp = _resolve_openrca2_node_service(
                        rc.get("service") or rc.get("component") or "", comp_to_svc
                    )
                    reason = str(
                        rc.get("fault_kind") or rc.get("chaos_type") or rc.get("reason") or ""
                    )
                    gt_items.append(
                        RootCauseItem(
                            component=comp,
                            reason=reason,
                            occurrence_datetime=str(rc.get("occurrence_datetime") or ""),
                        )
                    )
                elif isinstance(rc, str):
                    gt_items.append(
                        RootCauseItem(
                            component=_resolve_openrca2_node_service(rc, comp_to_svc)
                        )
                    )

            _, abn_m = self._load_parquet_pair(
                cdir, "normal_metrics.parquet", "abnormal_metrics.parquet", "metrics.parquet"
            )
            std_m = self._standardize_metrics(abn_m)
            # Prefer explicit env.json ABNORMAL_START/ABNORMAL_END when present
            if gt.get("ABNORMAL_START") and gt.get("ABNORMAL_END"):
                w_start = float(gt["ABNORMAL_START"])
                w_end = float(gt["ABNORMAL_END"])
                services = (
                    sorted(std_m["component"].dropna().astype(str).unique().tolist())
                    if not std_m.empty
                    else list(causal_graph.nodes)
                )
            elif not std_m.empty:
                w_start, w_end = float(std_m["timestamp"].min()), float(std_m["timestamp"].max())
                services = sorted(std_m["component"].dropna().astype(str).unique().tolist())
            else:
                w_start, w_end = 0.0, 600.0
                services = list(causal_graph.nodes)

            modalities: list[str] = []
            if any((cdir / f).exists() for f in ("abnormal_metrics.parquet", "metrics.parquet")):
                modalities.append("metrics")
            if any((cdir / f).exists() for f in ("abnormal_logs.parquet", "logs.parquet")):
                modalities.append("logs")
            if any((cdir / f).exists() for f in ("abnormal_traces.parquet", "traces.parquet")):
                modalities.append("traces")
            modalities = modalities or ["metrics"]

            case_id = str(gt.get("case_id") or gt.get("case") or f"openrca2_{system.lower()}_{idx:04d}")
            query_text = str(
                gt.get("query")
                or (
                    f"An incident occurred in {system} between "
                    f"{format_timestamp(w_start, tz=UTC8)} and {format_timestamp(w_end, tz=UTC8)} (UTC+8). "
                    "Investigate metrics, logs, and traces to identify the root-cause service(s) and fault kind."
                )
            )

            cases.append(
                RCACase(
                    case_id=case_id,
                    benchmark="openrca2",
                    system=system,
                    window_start=w_start,
                    window_end=w_end,
                    query_text=query_text,
                    num_faults=max(1, len(gt_items)),
                    asked_fields=["component", "reason"],
                    candidate_components=sorted(set(services) | {g.component for g in gt_items if g.component}),
                    candidate_reasons=sorted({g.reason for g in gt_items if g.reason}),
                    ground_truth=gt_items,
                    causal_graph=causal_graph,
                    scoring_points=None,
                    task_index=system,
                    available_modalities=modalities,
                    metadata={"case_dir": str(cdir)},
                )
            )

        self._cases_cache = cases
        return list(cases)

    def load_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> pd.DataFrame:
        if case.case_id not in self._metrics_cache:
            with self._cache_lock:
                if case.case_id not in self._metrics_cache:
                    cdir = Path(case.metadata["case_dir"])
                    _, abn = self._load_parquet_pair(
                        cdir, "normal_metrics.parquet", "abnormal_metrics.parquet", "metrics.parquet"
                    )
                    std = self._standardize_metrics(abn)
                    self._metrics_idx[case.case_id] = build_component_index(std, "component")
                    self._metrics_cache[case.case_id] = std
        df = self._metrics_cache[case.case_id]
        if df.empty:
            return df
        if component is not None:
            sub = self._metrics_idx.get(case.case_id, {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_metrics_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_baseline_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
    ) -> pd.DataFrame:
        if case.case_id not in self._baseline_cache:
            with self._cache_lock:
                if case.case_id not in self._baseline_cache:
                    cdir = Path(case.metadata["case_dir"])
                    norm, abn = self._load_parquet_pair(
                        cdir, "normal_metrics.parquet", "abnormal_metrics.parquet", "metrics.parquet"
                    )
                    std = self._standardize_metrics(norm if not norm.empty else abn)
                    self._baseline_idx[case.case_id] = build_component_index(std, "component")
                    self._baseline_cache[case.case_id] = std
        df = self._baseline_cache[case.case_id]
        if df.empty:
            return df
        if component is not None:
            sub = self._baseline_idx.get(case.case_id, {}).get(component.lower())
            return sub.copy() if sub is not None else empty_metrics_df()
        return df.copy()

    def load_logs(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        if "logs" not in case.available_modalities:
            return None
        if case.case_id not in self._logs_cache:
            with self._cache_lock:
                if case.case_id not in self._logs_cache:
                    cdir = Path(case.metadata["case_dir"])
                    _, abn = self._load_parquet_pair(
                        cdir, "normal_logs.parquet", "abnormal_logs.parquet", "logs.parquet"
                    )
                    std = self._standardize_logs(abn)
                    self._logs_idx[case.case_id] = build_component_index(std, "component")
                    self._logs_cache[case.case_id] = std
        df = self._logs_cache[case.case_id]
        if df.empty:
            return df
        if component is not None:
            sub = self._logs_idx.get(case.case_id, {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_logs_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_traces(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        if "traces" not in case.available_modalities:
            return None
        if case.case_id not in self._traces_cache:
            with self._cache_lock:
                if case.case_id not in self._traces_cache:
                    cdir = Path(case.metadata["case_dir"])
                    _, abn = self._load_parquet_pair(
                        cdir, "normal_traces.parquet", "abnormal_traces.parquet", "traces.parquet"
                    )
                    std = self._standardize_traces(abn)
                    self._traces_idx[case.case_id] = build_trace_component_index(std)
                    self._traces_cache[case.case_id] = std
        df = self._traces_cache[case.case_id]
        if df.empty:
            return df
        if component is not None:
            sub = self._traces_idx.get(case.case_id, {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_traces_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_topology(self, case: RCACase) -> dict[str, Any]:
        # Note: per OpenRCA 2.0 protocol, topology edges come from observed traces, NEVER GT graph!
        cached = self._topology_cache.get(case.case_id)
        if cached is not None:
            return {
                "components": list(cached["components"]),
                "hierarchy": {"services": list(cached["hierarchy"]["services"])},
                "edges": list(cached["edges"]),
                "modalities": list(cached["modalities"]),
            }

        with self._cache_lock:
            cached = self._topology_cache.get(case.case_id)
            if cached is None:
                components = set(case.candidate_components)
                edges_set: set[tuple[str, str]] = set()
                traces = self.load_traces(case)
                if traces is not None and not traces.empty:
                    unique_pairs = traces[["caller", "callee"]].dropna().drop_duplicates()
                    for su, sv in zip(
                        unique_pairs["caller"].astype(str), unique_pairs["callee"].astype(str)
                    ):
                        if su and sv and su != sv and su != "entry":
                            edges_set.add((su, sv))
                            components.add(su)
                            components.add(sv)
                sorted_comps = sorted(components)
                cached = {
                    "components": sorted_comps,
                    "hierarchy": {"services": list(sorted_comps)},
                    "edges": [
                        {"source": u, "target": v, "relation": "calls"}
                        for u, v in sorted(edges_set)
                    ],
                    "modalities": list(case.available_modalities),
                }
                self._topology_cache[case.case_id] = cached

        return {
            "components": list(cached["components"]),
            "hierarchy": {"services": list(cached["hierarchy"]["services"])},
            "edges": list(cached["edges"]),
            "modalities": list(cached["modalities"]),
        }
