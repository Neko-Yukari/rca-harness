"""OpenRCA 1.0 adapter supporting Bank, Telecom, Market/cloudbed-1, and Market/cloudbed-2.

Handles:
- Mixed seconds/milliseconds timestamps normalized to UTC+8 epoch seconds;
- ``query.csv`` parsing (``instruction``, ``scoring_points``, ``task_index``);
- Missing log modality on ``Telecom`` (returns None cleanly rather than raising);
- Long-format resource metrics AND wide-format app/business golden-signal CSVs.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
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
from rca_eval.schema import RCACase, RootCauseItem
from rca_eval.timeutil import (
    UTC8,
    format_timestamp,
    normalize_timestamp_series,
    parse_openrca_time_window,
    to_epoch_seconds,
)

# Exact regex patterns from official microsoft/OpenRCA main/evaluate.py
_COMP_PAT = re.compile(r"The (?:\d+-th|only) predicted root cause component is ([^\n]+)")
_REASON_PAT = re.compile(r"The (?:\d+-th|only) predicted root cause reason is ([^\n]+)")
_TIME_PAT = re.compile(
    r"The (?:\d+-th|only) root cause occurrence time is within 1 minutes \(i\.e\., <=1min\) of ([^\n]+)"
)

DEFAULT_OPENRCA_REASONS: dict[str, list[str]] = {
    "Bank": [
        "High CPU Usage",
        "High Memory Usage",
        "High Disk Space Usage",
        "High Disk I/O Read Usage",
        "High Disk I/O Write Usage",
        "Network Latency",
        "Network Packet Loss",
        "High JVM CPU Usage",
    ],
    "Telecom": [
        "cpu",
        "db_close",
        "io_read",
        "mem",
        "network",
    ],
    "Market": [
        "container CPU load",
        "container memory load",
        "container network latency",
        "container network packet loss",
        "container network packet retransmission",
        "container network packet corruption",
        "container process termination",
        "container read I/O load",
        "container write I/O load",
        "node CPU load",
        "node CPU spike",
        "node memory consumption",
        "node disk read I/O consumption",
        "node disk write I/O consumption",
        "node disk space consumption",
    ],
}


def parse_openrca_scoring_points(
    scoring_points: str,
) -> tuple[list[RootCauseItem], list[str], int]:
    """Parse OpenRCA scoring_points into RootCauseItems, asked_fields, and num_faults."""
    text = str(scoring_points or "")
    components = [m.strip() for m in _COMP_PAT.findall(text)]
    reasons = [m.strip() for m in _REASON_PAT.findall(text)]
    times = [m.strip() for m in _TIME_PAT.findall(text)]

    num_faults = max(len(components), len(reasons), len(times), 1)
    asked_fields: list[str] = []
    if times:
        asked_fields.append("datetime")
    if components:
        asked_fields.append("component")
    if reasons:
        asked_fields.append("reason")
    if not asked_fields:
        asked_fields = ["datetime", "component", "reason"]

    items: list[RootCauseItem] = []
    for i in range(num_faults):
        items.append(
            RootCauseItem(
                component=components[i] if i < len(components) else "",
                reason=reasons[i] if i < len(reasons) else "",
                occurrence_datetime=times[i] if i < len(times) else "",
            )
        )
    return items, asked_fields, num_faults


def _normalize_cmdb_id(raw_cmdb: str) -> tuple[str, Optional[str], Optional[str]]:
    """Normalize OpenRCA ``cmdb_id`` into ``(component, node, mesh_suffix)``.

    Handles:
    - Market container prefix: ``node-6.adservice2-0`` -> ``('adservice2-0', 'node-6', None)``
    - Market Istio ``metric_mesh.csv`` edge pairs:
      ``adservice-0.destination.frontend.adservice`` ->
      ``('adservice-0', None, 'destination.frontend.adservice')``
      ``shippingservice2-0.source.shippingservice2.jaeger-collector`` ->
      ``('shippingservice2-0', None, 'source.shippingservice2.jaeger-collector')``
    """
    text = str(raw_cmdb).strip()
    node_name: Optional[str] = None
    m = re.match(r"^(node-\d+)\.(.+)$", text, re.IGNORECASE)
    if m:
        node_name = m.group(1).strip()
        text = m.group(2).strip()

    mesh_suffix: Optional[str] = None
    low = text.lower()
    if ".source." in low or ".destination." in low:
        comp, rest = text.split(".", 1)
        return comp.strip(), node_name, rest.strip()

    return text, node_name, mesh_suffix


def _strip_node_pod_prefix(raw_cmdb: str) -> tuple[str, Optional[str]]:
    """Split OpenRCA Market ``node-6.adservice2-0`` into ``(pod, node)`` = ``('adservice2-0', 'node-6')``."""
    comp, node_name, _ = _normalize_cmdb_id(raw_cmdb)
    return comp, node_name


def _canonical_system_family(system: str) -> str:
    low = system.lower().strip()
    if low.startswith("bank"):
        return "Bank"
    if low.startswith("telecom"):
        return "Telecom"
    if low.startswith("market") or "cloudbed" in low:
        return "Market"
    return system


class OpenRCAAdapter(BaseBenchmarkAdapter):
    """Adapter for OpenRCA 1.0 (Bank, Telecom, Market / cloudbed-1 / cloudbed-2)."""

    benchmark_name = "openrca"

    def __init__(
        self,
        root_dir: str | Path,
        system: str,
        *,
        query_file: Optional[str | Path] = None,
        cloudbed: Optional[str] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.system = system
        self.system_family = _canonical_system_family(system)
        self.cloudbed = cloudbed
        if "/" in system and cloudbed is None:
            parts = system.split("/", 1)
            self.system_family = _canonical_system_family(parts[0])
            self.cloudbed = parts[1]

        self.system_dir = self._resolve_system_dir()
        self.query_file = (
            Path(query_file) if query_file is not None else self._resolve_query_file()
        )
        self._cache_lock = threading.RLock()
        self._cases_cache: Optional[list[RCACase]] = None
        self._day_metrics_cache: dict[str, pd.DataFrame] = {}
        self._day_metrics_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._day_pod_to_node_cache: dict[str, dict[str, str]] = {}
        self._day_logs_cache: dict[str, Optional[pd.DataFrame]] = {}
        self._day_logs_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._day_traces_cache: dict[str, Optional[pd.DataFrame]] = {}
        self._day_traces_idx: dict[str, dict[str, pd.DataFrame]] = {}
        self._day_topology_cache: dict[str, dict[str, Any]] = {}

    def _resolve_system_dir(self) -> Path:
        candidates = [
            self.root_dir / self.system,
            self.root_dir / self.system_family,
            self.root_dir / "dataset" / self.system,
            self.root_dir / "dataset" / self.system_family,
            self.root_dir,
        ]
        for cand in candidates:
            if cand.exists() and (
                (cand / "query.csv").exists()
                or (cand / "telemetry").exists()
                or (cand / "cloudbed-1").exists()
                or (cand / "cloudbed-2").exists()
            ):
                return cand
        return self.root_dir / self.system_family

    def _resolve_query_file(self) -> Path:
        candidates = [
            self.system_dir / "query.csv",
            self.root_dir / self.system_family / "query.csv",
            self.root_dir / "dataset" / self.system_family / "query.csv",
            self.root_dir / "query.csv",
        ]
        if self.cloudbed:
            candidates.insert(0, self.system_dir / self.cloudbed / "query.csv")
            candidates.insert(0, self.root_dir / self.system_family / self.cloudbed / "query.csv")
            candidates.insert(0, self.root_dir / "dataset" / self.system_family / self.cloudbed / "query.csv")
        for cand in candidates:
            if cand.exists():
                return cand
        return candidates[0]

    def _discover_query_sources(self) -> list[tuple[Optional[str], Path]]:
        """Return ``[(cloudbed, query_csv_path), ...]`` supporting aggregated Market cloudbeds."""
        if self.query_file.exists():
            return [(self.cloudbed, self.query_file)]
        if self.system_family == "Market" and self.cloudbed is None:
            sources: list[tuple[Optional[str], Path]] = []
            for cb in ("cloudbed-1", "cloudbed-2"):
                for base in (
                    self.system_dir,
                    self.root_dir / self.system_family,
                    self.root_dir / "dataset" / self.system_family,
                ):
                    qpath = base / cb / "query.csv"
                    if qpath.exists():
                        sources.append((cb, qpath))
                        break
            if sources:
                return sources
        return [(self.cloudbed, self.query_file)]

    def _telemetry_root(self, case: Optional[RCACase] = None) -> Path:
        cb = self.cloudbed or (case.metadata.get("cloudbed") if case else None)
        candidates: list[Path] = []
        if cb:
            candidates.extend(
                [
                    self.system_dir / cb / "telemetry",
                    self.system_dir / "telemetry" / cb,
                    self.root_dir / self.system_family / cb / "telemetry",
                ]
            )
        candidates.extend(
            [
                self.system_dir / "telemetry",
                self.root_dir / self.system_family / "telemetry",
                self.system_dir,
            ]
        )
        for cand in candidates:
            if cand.exists():
                return cand
        return candidates[0]

    def _date_dir_for_case(self, case: RCACase) -> Optional[Path]:
        tele_root = self._telemetry_root(case)
        if not tele_root.exists():
            return None
        dt = datetime.fromtimestamp(case.window_start, tz=UTC8)
        date_variants = [
            dt.strftime("%Y_%m_%d"),
            dt.strftime("%Y-%m-%d"),
            dt.strftime("%Y%m%d"),
        ]
        # Check direct date folders, or cloudbed-1 / cloudbed-2 subfolders
        search_roots = [tele_root]
        if not self.cloudbed and self.system_family == "Market":
            for cb in ("cloudbed-1", "cloudbed-2"):
                cb_tele = self.system_dir / cb / "telemetry"
                if cb_tele.exists():
                    search_roots.append(cb_tele)
        for sr in search_roots:
            for dname in date_variants:
                candidate = sr / dname
                if candidate.exists():
                    return candidate
            # Fallback: if telemetry files live directly under sr
            if any((sr / sub).exists() for sub in ("metric", "metrics", "trace", "traces")):
                return sr
        return None

    @property
    def has_logs(self) -> bool:
        return self.system_family != "Telecom"

    def list_cases(self) -> list[RCACase]:
        if self._cases_cache is not None:
            return list(self._cases_cache)

        query_sources = self._discover_query_sources()
        missing = [str(p) for _, p in query_sources if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"OpenRCA query.csv not found at {', '.join(missing)}"
            )

        all_gt_components: set[str] = set()
        all_gt_reasons: set[str] = set(DEFAULT_OPENRCA_REASONS.get(self.system_family, []))
        parsed_rows: list[tuple[int, Optional[str], pd.Series, list[RootCauseItem], list[str], int]] = []
        records_by_cb: dict[Optional[str], list[tuple[float, str]]] = {}

        # Also augment candidate components/reasons dynamically from record.csv when available,
        # and index (timestamp, component) per cloudbed for unbiased Week 10 evidence RCHR/FHS.
        for cb_name, qpath in query_sources:
            rec_path = qpath.parent / "record.csv"
            if rec_path.exists():
                rec_df = pd.read_csv(rec_path)
                for col in ("component", "cmdb_id"):
                    if col in rec_df.columns:
                        all_gt_components.update(
                            str(v).strip() for v in rec_df[col].dropna().unique() if str(v).strip()
                        )
                for col in ("reason", "fault_type"):
                    if col in rec_df.columns:
                        all_gt_reasons.update(
                            str(v).strip() for v in rec_df[col].dropna().unique() if str(v).strip()
                        )

                ts_col = next(
                    (c for c in ("timestamp", "datetime", "time", "start_time") if c in rec_df.columns),
                    None,
                )
                comp_col = next(
                    (c for c in ("component", "cmdb_id", "service", "pod") if c in rec_df.columns),
                    None,
                )
                if ts_col is not None and comp_col is not None and not rec_df.empty:
                    rec_ts = normalize_timestamp_series(rec_df[ts_col], default_tz=UTC8)
                    entries: list[tuple[float, str]] = []
                    for ts_val, comp_val in zip(rec_ts.tolist(), rec_df[comp_col].tolist()):
                        if pd.notna(ts_val) and pd.notna(comp_val):
                            c_str = str(comp_val).strip()
                            if c_str:
                                entries.append((float(ts_val), c_str))
                    records_by_cb[cb_name] = entries

            df = pd.read_csv(qpath)
            for idx, row in df.iterrows():
                scoring_points = str(row.get("scoring_points", ""))
                gt_items, asked_fields, num_faults = parse_openrca_scoring_points(scoring_points)
                for item in gt_items:
                    if item.component:
                        all_gt_components.add(item.component)
                    if item.reason:
                        all_gt_reasons.add(item.reason)
                parsed_rows.append((int(idx), cb_name, row, gt_items, asked_fields, num_faults))

        # Prefer observed GT/record reasons when present (avoid stale placeholder vocab)
        candidate_components = sorted(all_gt_components)
        candidate_reasons = sorted(all_gt_reasons)
        modalities = ["metrics", "traces"] if not self.has_logs else ["metrics", "logs", "traces"]

        cases: list[RCACase] = []
        for global_idx, (row_idx, cb_name, row, gt_items, asked_fields, num_faults) in enumerate(parsed_rows):
            instruction = str(row.get("instruction", ""))
            task_index = str(row.get("task_index", f"task_{row_idx}"))
            scoring_points = str(row.get("scoring_points", ""))

            w_start, w_end = parse_openrca_time_window(instruction, default_tz=UTC8)
            if w_start is None or w_end is None:
                raise ValueError(
                    f"Failed to parse OpenRCA time window from instruction "
                    f"(system={self.system!r}, cloudbed={cb_name!r}, row_id={row_idx}): {instruction!r}"
                )

            row_cb = cb_name or self.cloudbed
            if row_cb is None and "cloudbed" in row.index and pd.notna(row.get("cloudbed")):
                row_cb = str(row["cloudbed"])
            elif row_cb is None:
                m_cb = re.search(r"(cloudbed-[12])", instruction, re.IGNORECASE)
                if m_cb:
                    row_cb = m_cb.group(1).lower()

            sys_tag = self.system.replace("/", "_")
            if row_cb and row_cb not in sys_tag:
                case_id = f"openrca_{sys_tag}_{row_cb}_{row_idx:04d}"
            else:
                case_id = f"openrca_{sys_tag}_{global_idx:04d}"

            # Populate evidence_gt_components for Week 10 RCHR/FHS without altering RCACase.ground_truth
            # (cases whose scoring_points ask only datetime/reason still have real components in record.csv).
            sp_comps: list[str] = []
            for item in gt_items:
                if item.component and item.component not in sp_comps:
                    sp_comps.append(item.component)
            if sp_comps:
                evidence_gt_components = sp_comps
            else:
                cb_records = records_by_cb.get(cb_name, [])
                matched_comps: list[str] = []
                for r_ts, r_comp in cb_records:
                    if w_start <= r_ts <= w_end and r_comp not in matched_comps:
                        matched_comps.append(r_comp)
                evidence_gt_components = matched_comps

            cases.append(
                RCACase(
                    case_id=case_id,
                    benchmark="openrca",
                    system=self.system,
                    window_start=w_start,
                    window_end=w_end,
                    query_text=instruction,
                    num_faults=num_faults,
                    asked_fields=asked_fields,
                    candidate_components=list(candidate_components),
                    candidate_reasons=list(candidate_reasons),
                    ground_truth=gt_items,
                    causal_graph=None,
                    scoring_points=scoring_points,
                    task_index=task_index,
                    available_modalities=list(modalities),
                    metadata={
                        "row_id": row_idx,
                        "global_row_id": global_idx,
                        "system_family": self.system_family,
                        "cloudbed": row_cb,
                        "window_start_utc8": format_timestamp(w_start, tz=UTC8),
                        "window_end_utc8": format_timestamp(w_end, tz=UTC8),
                        "evidence_gt_components": evidence_gt_components,
                    },
                )
            )

        self._cases_cache = cases
        return list(cases)

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame:
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path)

    def _load_day_metrics(self, date_dir: Path) -> pd.DataFrame:
        key = str(date_dir)
        cached = self._day_metrics_cache.get(key)
        if cached is not None:
            return cached
        with self._cache_lock:
            cached = self._day_metrics_cache.get(key)
            if cached is not None:
                return cached
            return self._load_day_metrics_unlocked(date_dir, key)

    def _load_day_metrics_unlocked(self, date_dir: Path, key: str) -> pd.DataFrame:

        metric_dir = next(
            (date_dir / sub for sub in ("metric", "metrics") if (date_dir / sub).exists()),
            None,
        )
        if metric_dir is None:
            self._day_metrics_cache[key] = empty_metrics_df()
            return self._day_metrics_cache[key]

        frames: list[pd.DataFrame] = []
        pod_to_node: dict[str, str] = {}
        files = sorted(list(metric_dir.glob("*.csv")) + list(metric_dir.glob("*.parquet")))
        for fpath in files:
            raw = self._read_table(fpath)
            if raw.empty:
                continue
            ts_col = next(
                (c for c in ("timestamp", "time", "start_time", "startTime") if c in raw.columns), None
            )
            if ts_col is None:
                continue
            comp_col = next(
                (
                    c
                    for c in ("cmdb_id", "component", "service", "tc", "pod", "node", "instance")
                    if c in raw.columns
                ),
                None,
            )
            if comp_col is None:
                continue

            # Normalize Market "node-6.adservice2-0" (pod + node) AND Istio metric_mesh
            # "<pod>.source.<src>.<dst>" / "<pod>.destination.<src>.<dst>" onto pod + mesh KPI!
            raw_comps = raw[comp_col].astype(str)
            unique_raw = raw_comps.unique().tolist()
            comp_remap: dict[str, str] = {}
            mesh_remap: dict[str, str] = {}
            has_mesh = False
            for rc in unique_raw:
                pod_name, node_name, mesh_suffix = _normalize_cmdb_id(rc)
                comp_remap[rc] = pod_name
                if node_name:
                    pod_to_node[pod_name] = node_name
                if mesh_suffix:
                    mesh_remap[rc] = f"mesh.{mesh_suffix}:"
                    has_mesh = True
                else:
                    mesh_remap[rc] = ""
            norm_comps = raw_comps.map(comp_remap)
            mesh_prefixes = raw_comps.map(mesh_remap) if has_mesh else None

            ts_sec = normalize_timestamp_series(raw[ts_col], default_tz=UTC8)
            kpi_col = next(
                (c for c in ("kpi_name", "name", "metric") if c in raw.columns), None
            )
            if kpi_col is not None and "value" in raw.columns:
                kpi_series = raw[kpi_col].astype(str)
                if mesh_prefixes is not None:
                    kpi_series = mesh_prefixes + kpi_series
                part = pd.DataFrame(
                    {
                        "timestamp": ts_sec,
                        "component": norm_comps,
                        "kpi": kpi_series,
                        "value": pd.to_numeric(raw["value"], errors="coerce"),
                    }
                ).dropna(subset=["value"])
                frames.append(part)
            else:
                # Wide golden-signal format (e.g. metric_app.csv with rr, sr, cnt, mrt)
                skip = {ts_col, comp_col, "id", "index"}
                value_cols = [
                    c for c in raw.columns if c not in skip and pd.api.types.is_numeric_dtype(raw[c])
                ]
                for vcol in value_cols:
                    kpi_base = f"{fpath.stem}.{vcol}"
                    kpi_val: Any = (
                        (mesh_prefixes + kpi_base) if mesh_prefixes is not None else kpi_base
                    )
                    part = pd.DataFrame(
                        {
                            "timestamp": ts_sec,
                            "component": norm_comps,
                            "kpi": kpi_val,
                            "value": pd.to_numeric(raw[vcol], errors="coerce"),
                        }
                    ).dropna(subset=["value"])
                    frames.append(part)

        merged = pd.concat(frames, ignore_index=True) if frames else empty_metrics_df()
        self._day_metrics_idx[key] = build_component_index(merged, "component")
        self._day_metrics_cache[key] = merged
        self._day_pod_to_node_cache[key] = pod_to_node
        return merged

    def _load_day_logs(self, date_dir: Path) -> Optional[pd.DataFrame]:
        if not self.has_logs:
            return None
        key = str(date_dir)
        if key in self._day_logs_cache:
            return self._day_logs_cache[key]
        with self._cache_lock:
            if key in self._day_logs_cache:
                return self._day_logs_cache[key]
            return self._load_day_logs_unlocked(date_dir, key)

    def _load_day_logs_unlocked(self, date_dir: Path, key: str) -> Optional[pd.DataFrame]:

        log_dir = next(
            (date_dir / sub for sub in ("log", "logs") if (date_dir / sub).exists()),
            None,
        )
        if log_dir is None:
            self._day_logs_idx[key] = {}
            self._day_logs_cache[key] = empty_logs_df()
            return self._day_logs_cache[key]

        frames: list[pd.DataFrame] = []
        files = sorted(list(log_dir.glob("*.csv")) + list(log_dir.glob("*.parquet")))
        for fpath in files:
            raw = self._read_table(fpath)
            if raw.empty:
                continue
            ts_col = next((c for c in ("timestamp", "time") if c in raw.columns), None)
            comp_col = next(
                (c for c in ("cmdb_id", "component", "service", "pod", "container") if c in raw.columns),
                None,
            )
            msg_col = next(
                (c for c in ("value", "message", "content", "log", "body") if c in raw.columns),
                None,
            )
            if ts_col is None or comp_col is None or msg_col is None:
                continue
            level_col = next((c for c in ("level", "severity", "log_name") if c in raw.columns), None)
            messages = raw[msg_col].astype(str)
            if level_col is not None:
                levels = raw[level_col].astype(str)
            else:
                levels = messages.apply(self._infer_log_level)
            raw_log_comps = raw[comp_col].astype(str)
            log_comp_map = {rc: _strip_node_pod_prefix(rc)[0] for rc in raw_log_comps.unique()}
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                        "component": raw_log_comps.map(log_comp_map),
                        "level": levels,
                        "message": messages,
                    }
                )
            )

        merged = pd.concat(frames, ignore_index=True) if frames else empty_logs_df()
        self._day_logs_idx[key] = build_component_index(merged, "component")
        self._day_logs_cache[key] = merged
        return merged

    @staticmethod
    def _infer_log_level(msg: str) -> str:
        upper = msg.upper()
        if any(tok in upper for tok in ("ERROR", "EXCEPTION", "FATAL", "OOM", "FAIL", "TIMEOUT")):
            return "ERROR"
        if any(tok in upper for tok in ("WARN", "GC", "RETRY", "SLOW")):
            return "WARN"
        return "INFO"

    def _load_day_traces(self, date_dir: Path) -> Optional[pd.DataFrame]:
        key = str(date_dir)
        if key in self._day_traces_cache:
            return self._day_traces_cache[key]
        with self._cache_lock:
            if key in self._day_traces_cache:
                return self._day_traces_cache[key]
            return self._load_day_traces_unlocked(date_dir, key)

    def _load_day_traces_unlocked(self, date_dir: Path, key: str) -> Optional[pd.DataFrame]:

        trace_dir = next(
            (date_dir / sub for sub in ("trace", "traces") if (date_dir / sub).exists()),
            None,
        )
        if trace_dir is None:
            self._day_traces_cache[key] = empty_traces_df()
            return self._day_traces_cache[key]

        frames: list[pd.DataFrame] = []
        files = sorted(list(trace_dir.glob("*.csv")) + list(trace_dir.glob("*.parquet")))
        for fpath in files:
            raw = self._read_table(fpath)
            if raw.empty:
                continue
            ts_col = next(
                (c for c in ("timestamp", "start_time", "startTime", "time") if c in raw.columns), None
            )
            if ts_col is None:
                continue
            comp_col = next(
                (
                    c
                    for c in ("cmdb_id", "serviceName", "service", "component", "callee")
                    if c in raw.columns
                ),
                None,
            )
            span_col = next((c for c in ("span_id", "spanID", "id") if c in raw.columns), None)
            parent_col = next(
                (
                    c
                    for c in ("parent_span", "parent_span_id", "parentSpanID", "parent_id", "pid")
                    if c in raw.columns
                ),
                None,
            )
            trace_col = next(
                (c for c in ("trace_id", "traceID", "traceId") if c in raw.columns), None
            )
            dur_col = next(
                (
                    c
                    for c in ("duration", "duration_ms", "elapsed_time", "elapsedTime")
                    if c in raw.columns
                ),
                None,
            )
            status_col = next(
                (c for c in ("status_code", "status", "success", "error") if c in raw.columns), None
            )
            op_col = next(
                (
                    c
                    for c in ("operation", "dsName", "serviceName", "url", "span_name", "method")
                    if c in raw.columns
                ),
                None,
            )

            if comp_col:
                raw_callee = raw[comp_col].astype(str)
                callee_map = {rc: _strip_node_pod_prefix(rc)[0] for rc in raw_callee.unique()}
                callee = raw_callee.map(callee_map)
            else:
                callee = pd.Series(["unknown"] * len(raw))
            if "caller" in raw.columns:
                caller = raw["caller"].astype(str)
            elif span_col and parent_col:
                span_to_comp = dict(zip(raw[span_col].astype(str), callee))
                caller = raw[parent_col].astype(str).map(span_to_comp).fillna("entry")
            else:
                caller = pd.Series(["entry"] * len(raw))

            dur = pd.to_numeric(raw[dur_col], errors="coerce").fillna(0.0) if dur_col else pd.Series(0.0, index=raw.index)
            # OpenRCA durations may be in ms or us (heuristically convert >1e5 us values only if median > 1e4)
            if len(dur) > 0 and float(dur.median()) > 1e4:
                dur = dur / 1000.0

            if status_col:
                status_str = raw[status_col].astype(str)
                is_err = status_str.str.lower().isin({"false", "error", "err", "1", "fail", "failed"}) | (
                    pd.to_numeric(raw[status_col], errors="coerce").fillna(0) >= 400
                )
            else:
                status_str = pd.Series(["200"] * len(raw))
                is_err = pd.Series([False] * len(raw))

            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": normalize_timestamp_series(raw[ts_col], default_tz=UTC8),
                        "trace_id": raw[trace_col].astype(str) if trace_col else "",
                        "span_id": raw[span_col].astype(str) if span_col else "",
                        "parent_span_id": raw[parent_col].astype(str) if parent_col else "",
                        "caller": caller,
                        "callee": callee,
                        "duration_ms": dur.astype("float64"),
                        "is_error": is_err.astype(bool),
                        "status_code": status_str,
                        "operation": raw[op_col].astype(str) if op_col else "",
                    }
                )
            )

        merged = pd.concat(frames, ignore_index=True) if frames else empty_traces_df()
        self._day_traces_idx[key] = build_trace_component_index(merged)
        self._day_traces_cache[key] = merged
        return merged

    def load_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> pd.DataFrame:
        date_dir = self._date_dir_for_case(case)
        if date_dir is None:
            return empty_metrics_df()
        df = self._load_day_metrics(date_dir)
        if df.empty:
            return df
        if component is not None:
            sub = self._day_metrics_idx.get(str(date_dir), {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_metrics_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_baseline_metrics(
        self,
        case: RCACase,
        component: Optional[str] = None,
    ) -> pd.DataFrame:
        return self.load_metrics(case, component=component, start_time=None, end_time=None)

    def load_logs(
        self,
        case: RCACase,
        component: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        if not self.has_logs:
            return None
        date_dir = self._date_dir_for_case(case)
        if date_dir is None:
            return empty_logs_df()
        df = self._load_day_logs(date_dir)
        if df is None or df.empty:
            return df
        if component is not None:
            sub = self._day_logs_idx.get(str(date_dir), {}).get(component.lower())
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
        date_dir = self._date_dir_for_case(case)
        if date_dir is None:
            return empty_traces_df()
        df = self._load_day_traces(date_dir)
        if df is None or df.empty:
            return df
        if component is not None:
            sub = self._day_traces_idx.get(str(date_dir), {}).get(component.lower())
            if sub is None or sub.empty:
                return empty_traces_df()
            return slice_by_time(sub, start_time, end_time)
        return slice_by_time(df, start_time, end_time)

    def load_topology(self, case: RCACase) -> dict[str, Any]:
        # Day-level topology cache: shared across all cases on the same date_dir (50s -> <1ms!)
        date_dir = self._date_dir_for_case(case)
        cache_key = str(date_dir) if date_dir is not None else f"none::{case.case_id}"
        cached = self._day_topology_cache.get(cache_key)
        if cached is not None:
            return {
                "components": list(cached["components"]),
                "hierarchy": {
                    k: (dict(v) if isinstance(v, dict) else list(v))
                    for k, v in cached["hierarchy"].items()
                },
                "edges": list(cached["edges"]),
                "modalities": list(cached["modalities"]),
            }

        with self._cache_lock:
            cached = self._day_topology_cache.get(cache_key)
            if cached is None:
                components: set[str] = set(case.candidate_components)
                if date_dir is not None:
                    metrics_df = self._load_day_metrics(date_dir)
                else:
                    metrics_df = empty_metrics_df()
                if not metrics_df.empty:
                    components.update(
                        metrics_df["component"].dropna().astype(str).unique().tolist()
                    )

                edges_set: set[tuple[str, str]] = set()
                traces_df = (
                    self._load_day_traces(date_dir) if date_dir is not None else empty_traces_df()
                )
                if traces_df is not None and not traces_df.empty:
                    unique_pairs = traces_df[["caller", "callee"]].dropna().drop_duplicates()
                    for c1, c2 in zip(
                        unique_pairs["caller"].astype(str), unique_pairs["callee"].astype(str)
                    ):
                        if c1 and c2 and c1 != c2 and c1 != "entry":
                            edges_set.add((c1, c2))
                            components.add(c1)
                            components.add(c2)

                nodes: list[str] = []
                pods: list[str] = []
                services: list[str] = []
                pod_to_service: dict[str, str] = {}
                pod_to_node: dict[str, str] = {}

                if date_dir is not None:
                    pod_to_node = dict(self._day_pod_to_node_cache.get(str(date_dir), {}))
                    for pod, node in pod_to_node.items():
                        components.add(pod)
                        components.add(node)

                for comp in sorted(components):
                    low = comp.lower()
                    if (
                        low.startswith("node-")
                        or low.startswith("aiops-k8s")
                        or low.startswith("vm-")
                    ):
                        nodes.append(comp)
                    elif re.search(r"-\d+$", comp) or re.search(r"pod", low):
                        pods.append(comp)
                        svc = re.sub(r"-\d+$", "", comp)
                        if svc != comp:
                            pod_to_service[comp] = svc
                            services.append(svc)
                    else:
                        services.append(comp)

                edges = [
                    {"source": u, "target": v, "relation": "calls"}
                    for u, v in sorted(edges_set)
                ]
                for pod, svc in sorted(pod_to_service.items()):
                    edges.append({"source": svc, "target": pod, "relation": "owns_pod"})
                for pod, node in sorted(pod_to_node.items()):
                    edges.append({"source": node, "target": pod, "relation": "hosts_pod"})

                cached = {
                    "components": sorted(components),
                    "hierarchy": {
                        "nodes": sorted(set(nodes)),
                        "pods": sorted(set(pods)),
                        "services": sorted(set(services)),
                        "pod_to_service": pod_to_service,
                        "pod_to_node": pod_to_node,
                    },
                    "edges": edges,
                    "modalities": list(case.available_modalities),
                }
                self._day_topology_cache[cache_key] = cached

        return {
            "components": list(cached["components"]),
            "hierarchy": {
                k: (dict(v) if isinstance(v, dict) else list(v))
                for k, v in cached["hierarchy"].items()
            },
            "edges": list(cached["edges"]),
            "modalities": list(cached["modalities"]),
        }
