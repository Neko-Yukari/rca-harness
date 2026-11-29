"""RCAEval benchmark adapter supporting both HuggingFace Parquet and Zenodo CSV/JSON layouts.

Supported layouts:
1. HuggingFace ``phamquiluan/RCAEval``:
   ``<root>/cases.parquet`` + ``<root>/<case_dir>/{metrics,logs,traces}.parquet`` (+ optional ``inject_time.txt``)
2. Zenodo / local extracted layout:
   ``<root>/<suite>/<case_dir>/{metrics.json|data.csv|simple_metrics.csv, logs.csv, traces.csv, inject_time.txt}``

Strictly constructs blind query prompts (never exposing ground-truth service names or
directory names containing labels).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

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
from rca_eval.schema import RCACase, RootCauseItem
from rca_eval.timeutil import UTC8, format_timestamp, normalize_timestamp_series, to_epoch_seconds

_METRIC_SUFFIX_PATTERN = re.compile(
    r"_(cpu|mem|memory|disk|diskio|latency|lat|delay|loss|socket|error|err|workload|qps|rps|tx|rx|net).*$",
    re.IGNORECASE,
)


def extract_service_from_metric_col(col_name: str) -> tuple[str, str]:
    """Split an RCAEval wide metric column like ``carts_cpu`` or ``ts-order-service_latency-90``."""
    if "_" in col_name:
        idx = col_name.find("_")
        svc = col_name[:idx].strip()
        kpi = col_name[idx + 1 :].strip() or col_name
        return svc, kpi
    return col_name.strip(), "value"


def _parse_case_dir_label(dir_name: str) -> tuple[str, str, str]:
    """Parse ``{suite}_{service}_{fault}_{instance}`` directory names into (dataset, service, fault)."""
    # Example: re2ss_carts_cpu_1, re2tt_ts-order-service_delay_2, re1ob_adservice_mem_3
    m = re.match(r"^(re[123]|torai)(ob|ss|tt)_(.+)_([a-z0-9]+)_(\d+)$", dir_name, re.IGNORECASE)
    if m:
        suite = f"{m.group(1).upper()}-{m.group(2).upper()}"
        return suite, m.group(3), m.group(4)
    # Example: carts_cpu (when parent dir is RE2-SS and subdir is 1)
    parts = dir_name.rsplit("_", 1)
    if len(parts) == 2:
        return "RCAEval", parts[0], parts[1]
    return "RCAEval", dir_name, "unknown"


class RCAEvalAdapter(BaseBenchmarkAdapter):
    """Unified adapter for RCAEval (RE1 / RE2 / RE3, Parquet and CSV/JSON)."""

    benchmark_name = "rcaeval"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        datasets: Optional[Iterable[str]] = None,
        exclude_datasets: Optional[Iterable[str]] = None,
        post_window_seconds: float = 600.0,
        pre_window_seconds: float = 300.0,
        large_trace_threshold: int = 200_000,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.datasets = {d.upper() for d in datasets} if datasets is not None else None
        self.exclude_datasets = (
            {d.upper() for d in exclude_datasets} if exclude_datasets is not None else set()
        )
        self.post_window_seconds = float(post_window_seconds)
        self.pre_window_seconds = float(pre_window_seconds)
        self.large_trace_threshold = int(large_trace_threshold)
        self._cache_lock = threading.RLock()
        self._cases_cache: Optional[list[RCACase]] = None
        self._metrics_cache: dict[str, pd.DataFrame] = {}
        self._metrics_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._logs_cache: dict[str, Optional[pd.DataFrame]] = {}
        self._logs_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._traces_cache: dict[str, Optional[pd.DataFrame]] = {}
        self._traces_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._topology_cache: dict[str, dict[str, Any]] = {}

    def _dataset_allowed(self, dataset_name: str) -> bool:
        norm = dataset_name.upper()
        if norm in self.exclude_datasets:
            return False
        if self.datasets is not None and norm not in self.datasets:
            return False
        return True

    def _resolve_case_dir(self, case_rel: str) -> Path:
        direct = self.root_dir / case_rel
        if direct.exists():
            return direct
        # Search one level deeper (e.g. RE2-SS/<case_rel>)
        for sub in self.root_dir.iterdir():
            if sub.is_dir() and (sub / case_rel).exists():
                return sub / case_rel
        return direct

    def _read_inject_time(self, case_dir: Path, fallback_val: Any = None) -> Optional[float]:
        if fallback_val is not None and pd.notna(fallback_val):
            try:
                return to_epoch_seconds(fallback_val, default_tz=UTC8)
            except ValueError:
                pass
        txt_path = case_dir / "inject_time.txt"
        if txt_path.exists():
            raw = txt_path.read_text(encoding="utf-8").strip()
            if raw:
                return to_epoch_seconds(raw, default_tz=UTC8)
        return None

    def _detect_modalities(self, case_dir: Path) -> list[str]:
        mods: list[str] = []
        if any(
            (case_dir / fname).exists()
            for fname in ("metrics.parquet", "metrics.json", "data.csv", "simple_metrics.csv")
        ):
            mods.append("metrics")
        if any((case_dir / fname).exists() for fname in ("logs.parquet", "logs.csv")):
            mods.append("logs")
        if any((case_dir / fname).exists() for fname in ("traces.parquet", "traces.csv")):
            mods.append("traces")
        return mods or ["metrics"]

    def _load_raw_metrics_wide(self, case_dir: Path) -> pd.DataFrame:
        for fname in ("metrics.parquet", "data.csv", "simple_metrics.csv", "metrics.json"):
            fpath = case_dir / fname
            if not fpath.exists():
                continue
            if fname.endswith(".parquet"):
                df = pd.read_parquet(fpath)
            elif fname.endswith(".csv"):
                df = pd.read_csv(fpath)
            else:
                raw_json = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(raw_json, dict):
                    # Format: {metric_name: [[ts, val], ...]} or {metric_name: {ts: val}}
                    series_map: dict[str, pd.Series] = {}
                    for m_name, pts in raw_json.items():
                        if isinstance(pts, list) and pts and isinstance(pts[0], (list, tuple)):
                            idx = [p[0] for p in pts]
                            vals = [p[1] for p in pts]
                            series_map[m_name] = pd.Series(vals, index=idx)
                        elif isinstance(pts, dict):
                            series_map[m_name] = pd.Series(pts)
                    if series_map:
                        df = pd.DataFrame(series_map).reset_index().rename(columns={"index": "time"})
                    else:
                        df = pd.DataFrame(raw_json)
                else:
                    df = pd.DataFrame(raw_json)
            # Deduplicate columns (handles RCAEval duplicate 'time' column bug)
            df = df.loc[:, ~df.columns.duplicated()].copy()
            return df
        return pd.DataFrame()

    def _wide_to_long_metrics(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return empty_metrics_df()
        # Already long format
        if {"timestamp", "component", "kpi", "value"}.issubset(raw.columns):
            out = raw[["timestamp", "component", "kpi", "value"]].copy()
            out["timestamp"] = normalize_timestamp_series(out["timestamp"], default_tz=UTC8)
            out["value"] = pd.to_numeric(out["value"], errors="coerce")
            return out.dropna(subset=["value"])

        ts_col = next((c for c in ("time", "timestamp") if c in raw.columns), None)
        if ts_col is None:
            return empty_metrics_df()

        ts_sec = normalize_timestamp_series(raw[ts_col], default_tz=UTC8)
        metric_cols = [c for c in raw.columns if c != ts_col]
        if not metric_cols:
            return empty_metrics_df()

        melted = raw[metric_cols].copy()
        melted.insert(0, "timestamp", ts_sec)
        long_df = melted.melt(id_vars=["timestamp"], var_name="raw_col", value_name="value")
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        long_df = long_df.dropna(subset=["value"])
        if long_df.empty:
            return empty_metrics_df()

        parsed = long_df["raw_col"].map(extract_service_from_metric_col)
        long_df["component"] = [p[0] for p in parsed]
        long_df["kpi"] = [p[1] for p in parsed]
        return long_df[["timestamp", "component", "kpi", "value"]].reset_index(drop=True)

    def _discover_cases_from_parquet_index(self, index_path: Path) -> list[dict[str, Any]]:
        df = pd.read_parquet(index_path)
        records: list[dict[str, Any]] = []
        for idx, row in df.iterrows():
            ds = str(row.get("dataset", "RCAEval"))
            if not self._dataset_allowed(ds):
                continue
            case_rel = str(row.get("case") or row.get("case_id") or row.get("path") or idx)
            case_dir = self._resolve_case_dir(case_rel)
            if not case_dir.exists():
                continue
            rc_svc = str(
                row.get("root_cause_service")
                or row.get("service")
                or row.get("root_cause")
                or ""
            ).strip()
            fault = str(row.get("fault") or row.get("fault_type") or "").strip()
            inject_ts = self._read_inject_time(case_dir, row.get("inject_time"))
            records.append(
                {
                    "dataset": ds,
                    "case_rel": case_rel,
                    "case_dir": case_dir,
                    "root_cause_service": rc_svc,
                    "fault": fault,
                    "inject_time": inject_ts,
                    "time_start": row.get("time_start") if "time_start" in df.columns else None,
                    "time_end": row.get("time_end") if "time_end" in df.columns else None,
                }
            )
        return records

    def _discover_cases_from_filesystem(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen_dirs: set[Path] = set()
        for marker in ("metrics.parquet", "data.csv", "simple_metrics.csv", "metrics.json"):
            for fpath in sorted(self.root_dir.rglob(marker)):
                cdir = fpath.parent
                if cdir in seen_dirs:
                    continue
                seen_dirs.add(cdir)
                ds, svc, fault = _parse_case_dir_label(cdir.name)
                if ds == "RCAEval" and cdir.parent != self.root_dir:
                    # Handle <suite>/<service>_<fault>/<instance> layout
                    p_ds, p_svc, p_fault = _parse_case_dir_label(cdir.parent.name)
                    if cdir.parent.parent != self.root_dir:
                        ds = cdir.parent.parent.name
                    else:
                        ds = p_ds
                    if cdir.name.isdigit():
                        svc, fault = p_svc, p_fault
                if not self._dataset_allowed(ds):
                    continue
                inject_ts = self._read_inject_time(cdir)
                records.append(
                    {
                        "dataset": ds,
                        "case_rel": str(cdir.relative_to(self.root_dir)).replace("\\", "/"),
                        "case_dir": cdir,
                        "root_cause_service": svc,
                        "fault": fault,
                        "inject_time": inject_ts,
                    }
                )
        return records

    def list_cases(self) -> list[RCACase]:
        if self._cases_cache is not None:
            return list(self._cases_cache)

        index_path = self.root_dir / "cases.parquet"
        if index_path.exists():
            raw_records = self._discover_cases_from_parquet_index(index_path)
        else:
            raw_records = self._discover_cases_from_filesystem()

        cases: list[RCACase] = []
        for idx, rec in enumerate(raw_records):
            case_dir: Path = rec["case_dir"]
            ds: str = rec["dataset"]
            rc_svc: str = rec["root_cause_service"]
            fault: str = rec["fault"]
            modalities = self._detect_modalities(case_dir)

            # Inspect candidate services & time span from metrics header/time column
            wide = self._load_raw_metrics_wide(case_dir)
            ts_col = next((c for c in ("time", "timestamp") if c in wide.columns), None)
            if rec.get("time_start") is not None and rec.get("time_end") is not None and pd.notna(rec.get("time_start")) and pd.notna(rec.get("time_end")):
                t_min = to_epoch_seconds(rec["time_start"], default_tz=UTC8)
                t_max = to_epoch_seconds(rec["time_end"], default_tz=UTC8)
            elif ts_col is not None and len(wide) > 0:
                ts_vals = normalize_timestamp_series(wide[ts_col], default_tz=UTC8)
                t_min, t_max = float(ts_vals.min()), float(ts_vals.max())
            else:
                t_min, t_max = 0.0, 1200.0

            inject_ts = rec["inject_time"]
            if inject_ts is not None:
                w_start = max(t_min, inject_ts - 60.0)
                w_end = min(t_max, inject_ts + self.post_window_seconds)
                if w_end <= w_start:
                    w_start, w_end = t_min, t_max
            else:
                w_start, w_end = t_min, t_max

            services = sorted(
                {
                    extract_service_from_metric_col(c)[0]
                    for c in wide.columns
                    if c != ts_col and c not in {"timestamp", "component", "kpi", "value"}
                }
            )
            if not services and "component" in wide.columns:
                services = sorted(wide["component"].dropna().astype(str).unique().tolist())
            if rc_svc and rc_svc not in services:
                services = sorted(set(services) | {rc_svc})

            # Blind case_id & prompt: NEVER expose root_cause_service or raw directory label!
            case_id = f"rcaeval_{ds.lower().replace('-', '_')}_{idx:04d}"
            start_str = format_timestamp(w_start, tz=UTC8)
            end_str = format_timestamp(w_end, tz=UTC8)
            query_text = (
                f"An operational incident occurred in microservice system {ds} "
                f"within the time window from {start_str} to {end_str} (UTC+8). "
                "Investigate the telemetry using the available read-only tools and identify "
                "the root-cause service (return a ranked list of up to 5 suspect services, "
                "with the primary root-cause service first)."
            )

            cases.append(
                RCACase(
                    case_id=case_id,
                    benchmark="rcaeval",
                    system=ds,
                    window_start=w_start,
                    window_end=w_end,
                    query_text=query_text,
                    num_faults=1,
                    asked_fields=["component"],
                    candidate_components=services,
                    candidate_reasons=["cpu", "mem", "disk", "delay", "loss", "socket"],
                    ground_truth=[RootCauseItem(component=rc_svc, reason=fault)],
                    causal_graph=None,
                    scoring_points=None,
                    task_index=fault or "service_rca",
                    available_modalities=modalities,
                    metadata={
                        "case_dir": str(case_dir),
                        "inject_time": inject_ts,
                        "data_min_time": t_min,
                        "data_max_time": t_max,
                        "fault_type": fault,
                    },
                )
            )

        self._cases_cache = cases
        return list(cases)

    def _get_case_metrics(self, case: RCACase) -> pd.DataFrame:
        if case.case_id not in self._metrics_cache:
            with self._cache_lock:
                if case.case_id not in self._metrics_cache:
                    case_dir = Path(case.metadata["case_dir"])
                    wide = self._load_raw_metrics_wide(case_dir)
                    df = self._wide_to_long_metrics(wide)
                    self._metrics_idx[case.case_id] = build_component_index(df, "component")
                    self._metrics_cache[case.case_id] = df
        return self._metrics_cache[case.case_id]

    def load_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> pd.DataFrame:
        df = self._get_case_metrics(case)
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
        df = self._get_case_metrics(case)
        if df.empty:
            return df
        sub = (
            self._metrics_idx.get(case.case_id, {}).get(component.lower())
            if component is not None
            else df
        )
        if sub is None or sub.empty:
            return empty_metrics_df()
        inject_ts = case.metadata.get("inject_time")
        if inject_ts is not None:
            pre = sub["timestamp"].to_numpy(dtype="float64", copy=False) < float(inject_ts)
            if pre.any():
                return sub.iloc[pre.nonzero()[0]].copy()
        return sub.copy()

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
                    case_dir = Path(case.metadata["case_dir"])
                    raw: Optional[pd.DataFrame] = None
                    for fname in ("logs.parquet", "logs.csv"):
                        fpath = case_dir / fname
                        if fpath.exists():
                            raw = (
                                pd.read_parquet(fpath)
                                if fname.endswith(".parquet")
                                else pd.read_csv(fpath)
                            )
                            break
                    if raw is None or raw.empty:
                        ldf = empty_logs_df()
                    else:
                        ts_col = next((c for c in ("timestamp", "time") if c in raw.columns), None)
                        comp_col = next(
                            (
                                c
                                for c in ("container_name", "service", "component", "pod", "cmdb_id")
                                if c in raw.columns
                            ),
                            None,
                        )
                        msg_col = next(
                            (
                                c
                                for c in ("message", "log", "content", "value", "body")
                                if c in raw.columns
                            ),
                            None,
                        )
                        if ts_col and comp_col and msg_col:
                            msgs = raw[msg_col].astype(str)
                            levels = msgs.apply(
                                lambda m: "ERROR"
                                if any(k in m.upper() for k in ("ERROR", "EXCEPTION", "FAIL", "TIMEOUT"))
                                else ("WARN" if "WARN" in m.upper() else "INFO")
                            )
                            ldf = pd.DataFrame(
                                {
                                    "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                                    "component": raw[comp_col].astype(str),
                                    "level": levels,
                                    "message": msgs,
                                }
                            )
                        else:
                            ldf = empty_logs_df()
                    self._logs_idx[case.case_id] = build_component_index(ldf, "component")
                    self._logs_cache[case.case_id] = ldf

        df = self._logs_cache[case.case_id]
        if df is None or df.empty:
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
                    case_dir = Path(case.metadata["case_dir"])
                    raw: Optional[pd.DataFrame] = None
                    for fname in ("traces.parquet", "traces.csv"):
                        fpath = case_dir / fname
                        if fpath.exists():
                            raw = (
                                pd.read_parquet(fpath)
                                if fname.endswith(".parquet")
                                else pd.read_csv(fpath)
                            )
                            break
                    if raw is None or raw.empty:
                        self._traces_cache[case.case_id] = empty_traces_df()
                    else:
                        ts_col = next(
                            (
                                c
                                for c in ("startTimeMillis", "startTime", "timestamp", "time")
                                if c in raw.columns
                            ),
                            None,
                        )
                        comp_col = next(
                            (
                                c
                                for c in ("serviceName", "service", "component", "cmdb_id")
                                if c in raw.columns
                            ),
                            None,
                        )
                        span_col = next((c for c in ("spanID", "span_id") if c in raw.columns), None)
                        parent_col = next(
                            (
                                c
                                for c in ("parentSpanID", "parent_span_id", "parent_span")
                                if c in raw.columns
                            ),
                            None,
                        )
                        trace_col = next((c for c in ("traceID", "trace_id") if c in raw.columns), None)
                        dur_col = next((c for c in ("duration", "duration_ms") if c in raw.columns), None)
                        op_col = next(
                            (c for c in ("operationName", "operation", "span_name") if c in raw.columns),
                            None,
                        )
                        status_col = next(
                            (c for c in ("statusCode", "status_code", "error") if c in raw.columns),
                            None,
                        )

                        if ts_col is None or comp_col is None:
                            self._traces_cache[case.case_id] = empty_traces_df()
                        else:
                            # Normalize timestamps first; on 1M+ span tables (e.g. RE2-TT), filter
                            # to [window_start - 120, window_end + 120] BEFORE building span maps.
                            ts_sec = normalize_timestamp_series(raw[ts_col], default_tz=UTC8)
                            if len(raw) > self.large_trace_threshold:
                                win_mask = (ts_sec >= case.window_start - 120.0) & (
                                    ts_sec <= case.window_end + 120.0
                                )
                                if win_mask.any():
                                    raw = raw.loc[win_mask].reset_index(drop=True)
                                    ts_sec = ts_sec.loc[win_mask].reset_index(drop=True)

                            callee = raw[comp_col].astype(str)
                            if "caller" in raw.columns:
                                caller = raw["caller"].astype(str)
                            elif span_col and parent_col:
                                s_map = dict(zip(raw[span_col].astype(str), callee))
                                caller = raw[parent_col].astype(str).map(s_map).fillna("entry")
                            else:
                                caller = pd.Series(["entry"] * len(raw))

                            dur = (
                                pd.to_numeric(raw[dur_col], errors="coerce").fillna(0.0)
                                if dur_col
                                else pd.Series(0.0, index=raw.index)
                            )
                            if len(dur) > 0 and float(dur.median()) > 1e4:
                                dur = dur / 1000.0

                            if status_col:
                                st = raw[status_col].astype(str)
                                is_err = st.str.lower().isin({"true", "error", "err", "1", "2"}) | (
                                    pd.to_numeric(raw[status_col], errors="coerce").fillna(0) >= 400
                                )
                            else:
                                st = pd.Series(["OK"] * len(raw))
                                is_err = pd.Series([False] * len(raw))

                            tdf = pd.DataFrame(
                                {
                                    "timestamp": ts_sec,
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
                            self._traces_idx[case.case_id] = build_trace_component_index(tdf)
                            self._traces_cache[case.case_id] = tdf

        df = self._traces_cache[case.case_id]
        if df is None or df.empty:
            return df
        if component is not None:
            sub = self._traces_idx.get(case.case_id, {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_traces_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_topology(self, case: RCACase) -> dict[str, Any]:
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
                    for u, v in zip(
                        unique_pairs["caller"].astype(str), unique_pairs["callee"].astype(str)
                    ):
                        if u and v and u != v and u != "entry":
                            edges_set.add((u, v))
                            components.add(u)
                            components.add(v)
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
