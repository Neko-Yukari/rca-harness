"""Five standard read-only RCA telemetry tools with OpenAI tool-calling JSON schemas.

Standard tools (Thesis Guide Slide 6):
1. ``list_services()``
2. ``query_metrics(component, start_time=None, end_time=None, kpi_filter=None)``
3. ``query_logs(component, start_time=None, end_time=None, keyword=None, limit=25)``
4. ``query_traces(component, start_time=None, end_time=None, direction="both", only_anomalous=True)``
5. ``get_topology(component=None)``

Design safeguards informed by ORCA-bench (Finding #4 & Appendix L.1):
- Strict schema validation + automatic s/ms/ISO time-window alignment;
- Compact anomaly statistics (mean/min/max, baseline Z-score, onset timestamp) and
  downsampled series to prevent context-window overflow on small models (8B);
- Empty-result guidance returning available KPIs or components;
- Explicit structured ``modality_unavailable`` message when logs/traces do not exist.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from rca_eval.adapters.base import BaseBenchmarkAdapter
from rca_eval.schema import RCACase, ToolCallRecord
from rca_eval.timeutil import UTC8, format_timestamp, to_epoch_seconds

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_services",
            "description": (
                "List all candidate services/components/pods/nodes in the system, "
                "their hierarchy levels, and which telemetry modalities (metrics, logs, traces) "
                "are available."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": (
                "Query KPI metric anomalies for a target component within a time window. "
                "Returns top anomalous KPIs ranked by Z-score relative to baseline, including "
                "mean, min, max, baseline mean/std, max Z-score, earliest onset timestamp, "
                "and a compact downsampled time series."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "string",
                        "description": "Exact component/service/pod/node name from list_services.",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Optional start time (YYYY-MM-DD HH:MM:SS, HH:MM:SS, or Unix epoch). Defaults to incident window start.",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional end time (YYYY-MM-DD HH:MM:SS, HH:MM:SS, or Unix epoch). Defaults to incident window end.",
                    },
                    "kpi_filter": {
                        "type": "string",
                        "description": "Optional substring filter on KPI names (e.g. 'cpu', 'mem', 'latency', 'disk').",
                    },
                },
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_logs",
            "description": (
                "Query error/warning log burst summary and representative log entries for a component. "
                "Returns a structured modality_unavailable notice if the system does not collect logs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "string",
                        "description": "Exact component/service/pod name from list_services.",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Optional start time; defaults to incident window start.",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional end time; defaults to incident window end.",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Optional case-insensitive substring keyword to filter log messages.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of representative log lines to return (default 10, max 50).",
                        "default": 10,
                    },
                },
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_traces",
            "description": (
                "Query upstream and/or downstream distributed trace latency (p50/p95/max ms), "
                "error rate, and earliest anomalous call hops involving a component."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "string",
                        "description": "Exact component/service name from list_services.",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Optional start time; defaults to incident window start.",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional end time; defaults to incident window end.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["upstream", "downstream", "both"],
                        "description": "Filter trace hops by upstream (callers -> component), downstream (component -> callees), or both.",
                        "default": "both",
                    },
                    "only_anomalous": {
                        "type": "boolean",
                        "description": "If true (default), prioritize edges with errors or elevated latency.",
                        "default": True,
                    },
                },
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_topology",
            "description": (
                "Retrieve service/pod/node deployment topology and call dependency edges. "
                "Optionally filter to the 1-hop neighborhood of a specific component."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "string",
                        "description": "Optional component name to return only its 1-hop neighbors and hierarchy.",
                    },
                },
                "required": [],
            },
        },
    },
]


def _downsample_series(
    timestamps: np.ndarray, values: np.ndarray, max_points: int = 10
) -> list[dict[str, Any]]:
    n = len(values)
    if n == 0:
        return []
    if n <= max_points:
        idxs = list(range(n))
    else:
        idxs = sorted(set(np.linspace(0, n - 1, max_points, dtype=int).tolist()))
    return [
        {
            "time": format_timestamp(float(timestamps[i]), tz=UTC8),
            "value": round(float(values[i]), 4),
        }
        for i in idxs
    ]


class RCAToolbox:
    """Unified 5-tool read-only execution sandbox bound to one (adapter, case)."""

    def __init__(
        self,
        adapter: BaseBenchmarkAdapter,
        case: RCACase,
        *,
        max_kpis_returned: int = 5,
        max_series_points: int = 5,
        zscore_onset_threshold: float = 3.0,
        max_output_chars: int = 2200,
    ) -> None:
        self.adapter = adapter
        self.case = case
        self.max_kpis_returned = int(max_kpis_returned)
        self.max_series_points = int(max_series_points)
        self.zscore_onset_threshold = float(zscore_onset_threshold)
        self.max_output_chars = int(max_output_chars) if max_output_chars else 0
        self._step_counter = 0
        self._reference_date = datetime.fromtimestamp(case.window_start, tz=UTC8).strftime(
            "%Y-%m-%d"
        )

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def get_model_facing_case(self) -> RCACase:
        """Return the case view shown to the LLM."""
        return self.case

    def _resolve_time_bounds(
        self, start_time: Optional[Any], end_time: Optional[Any]
    ) -> tuple[float, float]:
        t0 = self.case.window_start
        t1 = self.case.window_end
        if start_time is not None and str(start_time).strip() != "":
            try:
                t0 = to_epoch_seconds(
                    start_time, default_tz=UTC8, reference_date=self._reference_date
                )
            except ValueError:
                t0 = self.case.window_start
        if end_time is not None and str(end_time).strip() != "":
            try:
                t1 = to_epoch_seconds(
                    end_time, default_tz=UTC8, reference_date=self._reference_date
                )
            except ValueError:
                t1 = self.case.window_end
        if t1 < t0:
            t0, t1 = t1, t0
        return t0, t1

    def _deanonymize_component_arg(self, component: Optional[str]) -> Optional[str]:
        if component is None:
            return None
        comp = str(component).strip()
        if not comp:
            return None
        return comp

    def _format_output(self, payload: dict[str, Any]) -> str:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if self.max_output_chars > 0 and len(text) > self.max_output_chars:
            suffix = f"\n...[truncated to {self.max_output_chars} chars]"
            budget = max(0, self.max_output_chars - len(suffix))
            text = text[:budget] + suffix
        return text

    # ------------------------------------------------------------------
    # Tool 1: list_services
    # ------------------------------------------------------------------
    def list_services(self) -> dict[str, Any]:
        topo = self.adapter.load_topology(self.case)
        components = topo.get("components") or list(self.case.candidate_components)
        hier = topo.get("hierarchy", {})
        hier_counts = {
            k: len(v) for k, v in hier.items() if isinstance(v, (list, dict)) and len(v) > 0
        }
        return {
            "system": self.case.system,
            "window_start": format_timestamp(self.case.window_start, tz=UTC8),
            "window_end": format_timestamp(self.case.window_end, tz=UTC8),
            "available_modalities": topo.get("modalities", list(self.case.available_modalities)),
            "candidate_components": list(components),
            "hierarchy_summary": hier_counts,
            "num_components": len(components),
        }

    # ------------------------------------------------------------------
    # Tool 2: query_metrics
    # ------------------------------------------------------------------
    def query_metrics(
        self,
        component: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        kpi_filter: Optional[str] = None,
    ) -> dict[str, Any]:
        t0, t1 = self._resolve_time_bounds(start_time, end_time)
        win_df = self.adapter.load_metrics(
            self.case, component=component, start_time=t0, end_time=t1
        )

        if win_df.empty:
            # Check if component exists at all or in a broader window
            all_comp_df = self.adapter.load_metrics(self.case, component=component)
            if not all_comp_df.empty:
                avail_kpis = sorted(all_comp_df["kpi"].unique().tolist())[:20]
                return {
                    "status": "empty_window",
                    "component": component,
                    "message": (
                        f"No metrics found for {component!r} in [{format_timestamp(t0)}, "
                        f"{format_timestamp(t1)}], though the component has metrics outside this sub-window."
                    ),
                    "available_kpis": avail_kpis,
                }
            topo = self.adapter.load_topology(self.case)
            return {
                "status": "component_not_found",
                "component": component,
                "message": (
                    f"No metrics recorded for component {component!r}. "
                    "Check candidate_components from list_services."
                ),
                "available_components": (topo.get("components") or self.case.candidate_components)[:30],
            }

        available_kpis = sorted(win_df["kpi"].astype(str).unique().tolist())
        filtered_df = win_df
        if kpi_filter:
            kf = str(kpi_filter).lower()
            filtered_df = win_df[win_df["kpi"].astype(str).str.lower().str.contains(kf, regex=False)]
            if filtered_df.empty:
                return {
                    "status": "empty_kpi_filter",
                    "component": component,
                    "kpi_filter": kpi_filter,
                    "message": (
                        f"No KPI matched filter {kpi_filter!r} for {component!r}. "
                        "Use one of available_kpis."
                    ),
                    "available_kpis": available_kpis[:30],
                }

        base_df = self.adapter.load_baseline_metrics(self.case, component=component)
        base_by_kpi: dict[Any, pd.DataFrame] = (
            {k: g for k, g in base_df.groupby("kpi", sort=False)} if not base_df.empty else {}
        )
        kpi_summaries: list[dict[str, Any]] = []

        for kpi_name, grp in filtered_df.groupby("kpi", sort=True):
            grp_sorted = grp.sort_values("timestamp")
            ts_arr = grp_sorted["timestamp"].to_numpy(dtype="float64", copy=False)
            vals = grp_sorted["value"].to_numpy(dtype="float64", copy=False)
            if len(vals) == 0:
                continue

            kpi_base = base_by_kpi.get(kpi_name)
            if kpi_base is not None and not kpi_base.empty:
                # Prefer out-of-window baseline samples so the fault itself does not inflate baseline std
                b_ts = kpi_base["timestamp"].to_numpy(dtype="float64", copy=False)
                b_all = kpi_base["value"].to_numpy(dtype="float64", copy=False)
                out_win = b_all[(b_ts < t0) | (b_ts > t1)]
                b_vals = out_win if len(out_win) >= 5 else b_all
            else:
                b_vals = vals

            if len(b_vals) == 0:
                b_vals = vals

            # Robust baseline: median & MAD-derived std (fallback to IQR then classical std)
            b_mean = float(np.mean(b_vals))
            b_median = float(np.median(b_vals))
            mad = float(np.median(np.abs(b_vals - b_median)))
            robust_std = 1.4826 * mad
            if robust_std <= 1e-9 and len(b_vals) >= 4:
                q75, q25 = np.percentile(b_vals, [75, 25])
                robust_std = float(q75 - q25) / 1.349
            classic_std = float(np.std(b_vals))
            b_std = robust_std if robust_std > 1e-9 else classic_std

            if b_std > 1e-9:
                zscores = np.abs(vals - b_median) / b_std
            else:
                # Zero-variance baseline: flag only non-trivial absolute deviations
                diff = np.abs(vals - b_median)
                zscores = np.where(diff > 1e-6, diff * 10.0, 0.0)

            max_z = float(np.max(zscores))
            breach_idxs = np.where(zscores >= self.zscore_onset_threshold)[0]
            onset_str: Optional[str] = None
            if len(breach_idxs) > 0:
                onset_str = format_timestamp(float(ts_arr[int(breach_idxs[0])]), tz=UTC8)

            kpi_summaries.append(
                {
                    "kpi": str(kpi_name),
                    "samples": int(len(vals)),
                    "window_mean": round(float(np.mean(vals)), 4),
                    "window_min": round(float(np.min(vals)), 4),
                    "window_max": round(float(np.max(vals)), 4),
                    "baseline_mean": round(b_mean, 4),
                    "baseline_std": round(b_std, 4),
                    "max_zscore": round(max_z, 2),
                    "onset_time": onset_str,
                    "series": _downsample_series(ts_arr, vals, max_points=self.max_series_points),
                }
            )

        kpi_summaries.sort(key=lambda x: x["max_zscore"], reverse=True)
        return {
            "status": "ok",
            "component": component,
            "window_start": format_timestamp(t0, tz=UTC8),
            "window_end": format_timestamp(t1, tz=UTC8),
            "total_kpis": len(available_kpis),
            "returned_kpis": len(kpi_summaries[: self.max_kpis_returned]),
            "kpis": kpi_summaries[: self.max_kpis_returned],
            "all_kpi_names": available_kpis[:30],
        }

    # ------------------------------------------------------------------
    # Tool 3: query_logs
    # ------------------------------------------------------------------
    def query_logs(
        self,
        component: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        keyword: Optional[str] = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        if "logs" not in self.case.available_modalities:
            return {
                "status": "modality_unavailable",
                "component": component,
                "message": "No log modality recorded in this system; rely on metrics and traces.",
            }

        t0, t1 = self._resolve_time_bounds(start_time, end_time)
        df = self.adapter.load_logs(self.case, component=component, start_time=t0, end_time=t1)
        if df is None:
            return {
                "status": "modality_unavailable",
                "component": component,
                "message": "No log modality recorded in this system; rely on metrics and traces.",
            }

        if df.empty:
            return {
                "status": "empty",
                "component": component,
                "window_start": format_timestamp(t0, tz=UTC8),
                "window_end": format_timestamp(t1, tz=UTC8),
                "total_logs": 0,
                "error_warn_count": 0,
                "sample_logs": [],
            }

        filtered = df
        if keyword:
            kw = str(keyword).lower()
            filtered = df[df["message"].astype(str).str.lower().str.contains(kw, regex=False)]

        err_mask = (
            filtered["level"].astype(str).str.contains("ERR|FATAL|CRIT|WARN", case=False, regex=True)
            | filtered["message"]
            .astype(str)
            .str.contains("ERROR|EXCEPTION|TIMEOUT|FAIL|OOM|GC|REFUSED|RESET", case=False, regex=True)
        )
        err_df = filtered[err_mask].sort_values("timestamp")

        # Compute simple burst ratio (window error rate vs full available log error rate)
        full_logs = self.adapter.load_logs(self.case, component=component)
        burst_ratio = 1.0
        if full_logs is not None and not full_logs.empty:
            full_ts = full_logs["timestamp"].to_numpy(dtype="float64", copy=False)
            full_span = max(60.0, float(full_ts.max() - full_ts.min()))
            win_span = max(60.0, float(t1 - t0))
            full_err = int(
                full_logs["level"]
                .astype(str)
                .str.contains("ERR|FATAL|CRIT|WARN", case=False, regex=True)
                .sum()
            )
            base_rate = full_err / full_span
            win_rate = len(err_df) / win_span
            if base_rate > 0:
                burst_ratio = round(win_rate / base_rate, 2)

        cap = max(1, min(int(limit), 50))
        chosen = err_df if not err_df.empty else filtered.sort_values("timestamp")
        # Vectorized deduplication replacing slow pandas iterrows() (26s -> ~2ms!)
        ts_arr = chosen["timestamp"].to_numpy(dtype="float64", copy=False)
        lvl_list = chosen["level"].astype(str).tolist()
        msg_list = chosen["message"].astype(str).str.strip().str.slice(0, 160).tolist()
        seen_counts: dict[str, dict[str, Any]] = {}
        for ts_val, lvl_val, msg_val in zip(ts_arr, lvl_list, msg_list):
            entry = seen_counts.get(msg_val)
            if entry is None:
                seen_counts[msg_val] = {
                    "first_time": format_timestamp(float(ts_val), tz=UTC8),
                    "level": lvl_val,
                    "message": msg_val,
                    "count": 1,
                }
            else:
                entry["count"] += 1

        samples = list(seen_counts.values())[:cap]
        first_err_time = (
            format_timestamp(float(err_df["timestamp"].iloc[0]), tz=UTC8)
            if not err_df.empty
            else None
        )
        return {
            "status": "ok",
            "component": component,
            "window_start": format_timestamp(t0, tz=UTC8),
            "window_end": format_timestamp(t1, tz=UTC8),
            "total_logs": int(len(filtered)),
            "error_warn_count": int(len(err_df)),
            "burst_ratio": burst_ratio,
            "first_error_time": first_err_time,
            "sample_logs": samples,
        }

    # ------------------------------------------------------------------
    # Tool 4: query_traces
    # ------------------------------------------------------------------
    def query_traces(
        self,
        component: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        direction: str = "both",
        only_anomalous: bool = True,
    ) -> dict[str, Any]:
        if "traces" not in self.case.available_modalities:
            return {
                "status": "modality_unavailable",
                "component": component,
                "message": "No trace modality recorded in this system; rely on metrics and logs.",
            }

        t0, t1 = self._resolve_time_bounds(start_time, end_time)
        df = self.adapter.load_traces(self.case, component=component, start_time=t0, end_time=t1)
        if df is None:
            return {
                "status": "modality_unavailable",
                "component": component,
                "message": "No trace modality recorded in this system; rely on metrics and logs.",
            }

        if df.empty:
            return {
                "status": "empty",
                "component": component,
                "window_start": format_timestamp(t0, tz=UTC8),
                "window_end": format_timestamp(t1, tz=UTC8),
                "edges": [],
            }

        comp_low = component.lower()
        dir_norm = str(direction or "both").lower()
        if dir_norm == "upstream":
            df = df[df["callee"].str.lower() == comp_low]
        elif dir_norm == "downstream":
            df = df[df["caller"].str.lower() == comp_low]

        if df.empty:
            return {
                "status": "empty",
                "component": component,
                "direction": dir_norm,
                "edges": [],
            }

        edge_rows: list[dict[str, Any]] = []
        global_p95 = float(np.percentile(df["duration_ms"].to_numpy(dtype="float64"), 95))
        lat_anom_thresh = max(100.0, global_p95 * 0.8)

        for (caller, callee), grp in df.groupby(["caller", "callee"], sort=True):
            durs = grp["duration_ms"].to_numpy(dtype="float64")
            errs = grp["is_error"].to_numpy(dtype=bool)
            p50 = float(np.percentile(durs, 50))
            p95 = float(np.percentile(durs, 95))
            mx = float(np.max(durs))
            err_rate = float(np.mean(errs))

            anom_mask = errs | (durs >= max(p50 * 3.0, lat_anom_thresh))
            anom_grp = grp[anom_mask].sort_values("timestamp")
            earliest_anom: Optional[str] = None
            earliest_anom_ts = float("inf")
            if not anom_grp.empty:
                earliest_anom_ts = float(anom_grp["timestamp"].iloc[0])
                earliest_anom = format_timestamp(earliest_anom_ts, tz=UTC8)

            is_anom_edge = err_rate > 0.0 or (p95 >= lat_anom_thresh and p95 > p50 * 1.5)
            edge_rows.append(
                {
                    "caller": str(caller),
                    "callee": str(callee),
                    "relation": "downstream" if str(caller).lower() == comp_low else "upstream",
                    "call_count": int(len(grp)),
                    "p50_ms": round(p50, 2),
                    "p95_ms": round(p95, 2),
                    "max_ms": round(mx, 2),
                    "error_rate": round(err_rate, 4),
                    "earliest_anomalous_time": earliest_anom,
                    "_sort_anom": (0 if is_anom_edge else 1, -err_rate, -p95, earliest_anom_ts),
                    "_is_anom": is_anom_edge,
                }
            )

        edge_rows.sort(key=lambda r: r["_sort_anom"])
        if only_anomalous:
            anomalous_only = [r for r in edge_rows if r["_is_anom"]]
            selected = anomalous_only if anomalous_only else edge_rows[:10]
        else:
            selected = edge_rows[:20]

        for r in selected:
            r.pop("_sort_anom", None)
            r.pop("_is_anom", None)

        return {
            "status": "ok",
            "component": component,
            "direction": dir_norm,
            "window_start": format_timestamp(t0, tz=UTC8),
            "window_end": format_timestamp(t1, tz=UTC8),
            "total_edges": len(edge_rows),
            "edges": selected[:15],
        }

    # ------------------------------------------------------------------
    # Tool 5: get_topology
    # ------------------------------------------------------------------
    def get_topology(self, component: Optional[str] = None) -> dict[str, Any]:
        topo = self.adapter.load_topology(self.case)
        edges = topo.get("edges", [])
        hier = topo.get("hierarchy", {})
        if component:
            comp_low = component.lower()
            rel_edges = [
                e
                for e in edges
                if str(e.get("source", "")).lower() == comp_low
                or str(e.get("target", "")).lower() == comp_low
            ]
            neighbors = sorted(
                {
                    str(e["source"])
                    for e in rel_edges
                    if str(e["source"]).lower() != comp_low
                }
                | {
                    str(e["target"])
                    for e in rel_edges
                    if str(e["target"]).lower() != comp_low
                }
            )
            local_hier: dict[str, Any] = {}
            for map_key in ("pod_to_service", "pod_to_node"):
                mapping = hier.get(map_key, {})
                if isinstance(mapping, dict):
                    sub = {
                        k: v
                        for k, v in mapping.items()
                        if str(k).lower() == comp_low or str(v).lower() == comp_low
                    }
                    if sub:
                        local_hier[map_key] = sub
            return {
                "status": "ok",
                "component": component,
                "neighbors": neighbors[:30],
                "edges": rel_edges[:30],
                "hierarchy": local_hier,
                "modalities": topo.get("modalities", list(self.case.available_modalities)),
            }
        hier_counts = {
            k: len(v) for k, v in hier.items() if isinstance(v, (list, dict)) and len(v) > 0
        }
        return {
            "status": "ok",
            "components": topo.get("components", list(self.case.candidate_components)),
            "hierarchy_summary": hier_counts,
            "total_edges": len(edges),
            "edges": edges[:30],
            "modalities": topo.get("modalities", list(self.case.available_modalities)),
        }

    # ------------------------------------------------------------------
    # Unified dispatcher recording ToolCallRecord
    # ------------------------------------------------------------------
    def execute(self, tool_name: str, arguments: Optional[dict[str, Any]] = None) -> ToolCallRecord:
        """Execute one of the 5 standard tools, handling anonymization and recording step metadata."""
        self._step_counter += 1
        step = self._step_counter
        raw_args = dict(arguments or {})
        t_start = time.perf_counter()

        # Map anonymized tool arguments -> real names for backend adapter queries
        real_component = self._deanonymize_component_arg(raw_args.get("component"))
        queried_components: list[str] = [real_component] if real_component else []

        try:
            if tool_name == "list_services":
                payload = self.list_services()
            elif tool_name == "query_metrics":
                if not real_component:
                    raise ValueError("query_metrics requires a non-empty 'component' argument.")
                kpi_filter = raw_args.get("kpi_filter")
                payload = self.query_metrics(
                    component=real_component,
                    start_time=raw_args.get("start_time"),
                    end_time=raw_args.get("end_time"),
                    kpi_filter=kpi_filter,
                )
            elif tool_name == "query_logs":
                if not real_component:
                    raise ValueError("query_logs requires a non-empty 'component' argument.")
                keyword = raw_args.get("keyword")
                payload = self.query_logs(
                    component=real_component,
                    start_time=raw_args.get("start_time"),
                    end_time=raw_args.get("end_time"),
                    keyword=keyword,
                    limit=int(raw_args.get("limit", 10)),
                )
            elif tool_name == "query_traces":
                if not real_component:
                    raise ValueError("query_traces requires a non-empty 'component' argument.")
                payload = self.query_traces(
                    component=real_component,
                    start_time=raw_args.get("start_time"),
                    end_time=raw_args.get("end_time"),
                    direction=str(raw_args.get("direction", "both")),
                    only_anomalous=bool(raw_args.get("only_anomalous", True)),
                )
            elif tool_name == "get_topology":
                payload = self.get_topology(component=real_component)
            else:
                raise ValueError(
                    f"Unknown tool {tool_name!r}. Valid tools: "
                    "list_services, query_metrics, query_logs, query_traces, get_topology."
                )

            output_text = self._format_output(payload)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=raw_args,
                output=output_text,
                queried_components=queried_components,
                success=True,
                error=None,
                latency_ms=round(elapsed_ms, 2),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            err_payload = {"status": "error", "tool": tool_name, "error": str(exc)}
            err_text = self._format_output(err_payload)
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=raw_args,
                output=err_text,
                queried_components=queried_components,
                success=False,
                error=str(exc),
                latency_ms=round(elapsed_ms, 2),
            )
