"""Shared pytest fixtures and deterministic mock LLM clients."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import pytest

from rca_eval.adapters.base import InMemoryAdapter
from rca_eval.agents.llm_client import LLMResponse, LLMToolCall
from rca_eval.schema import CausalGraph, RCACase, RootCauseItem
from rca_eval.timeutil import UTC8, to_epoch_seconds


class ScriptedLLMClient:
    """Deterministic mock LLM client for offline unit testing (supports scripted turns or callbacks)."""

    def __init__(
        self,
        responses: Optional[list[LLMResponse]] = None,
        *,
        responder: Optional[Callable[[list[dict[str, Any]], Optional[list[dict[str, Any]]], int], LLMResponse]] = None,
        model: str = "mock-qwen3-8b",
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._responder = responder
        self.call_history: list[dict[str, Any]] = []
        self._idx = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.6,
        seed: Optional[int] = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.call_history.append(
            {
                "messages": list(messages),
                "tools": tools,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
            }
        )
        if self._responder is not None:
            return self._responder(messages, tools, seed or 0)
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return LLMResponse(content="{}", usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


@pytest.fixture
def synthetic_incident_adapter() -> tuple[InMemoryAdapter, RCACase]:
    """Rich 4-service synthetic incident (frontend -> order-service -> payment-service -> inventory-db)."""
    t0 = to_epoch_seconds("2025-05-01 14:00:00", default_tz=UTC8)
    t1 = to_epoch_seconds("2025-05-01 14:30:00", default_tz=UTC8)
    fault_ts = to_epoch_seconds("2025-05-01 14:05:00", default_tz=UTC8)

    components = ["frontend", "order-service", "payment-service", "inventory-db"]
    scoring_points = (
        "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2025-05-01 14:05:00\n"
        "The only predicted root cause component is inventory-db\n"
        "The only predicted root cause reason is High Disk Space Usage"
    )
    case = RCACase(
        case_id="syn_0001",
        benchmark="openrca",
        system="ShopSim",
        window_start=t0,
        window_end=t1,
        query_text=(
            "Between 2025-05-01 14:00:00 and 2025-05-01 14:30:00, checkout errors spiked on frontend "
            "and order-service. Identify the root cause occurrence datetime, component, and reason."
        ),
        num_faults=1,
        asked_fields=["datetime", "component", "reason"],
        candidate_components=components,
        candidate_reasons=["High CPU Usage", "High Memory Usage", "High Disk Space Usage", "Network Latency"],
        ground_truth=[
            RootCauseItem(
                component="inventory-db",
                reason="High Disk Space Usage",
                occurrence_datetime="2025-05-01 14:05:00",
            )
        ],
        causal_graph=CausalGraph(
            nodes=["inventory-db", "payment-service", "order-service", "frontend"],
            edges=[
                ("inventory-db", "payment-service"),
                ("payment-service", "order-service"),
                ("order-service", "frontend"),
            ],
            alarm_nodes=["frontend"],
        ),
        scoring_points=scoring_points,
        task_index="task_7",
        available_modalities=["metrics", "logs", "traces"],
    )

    # Full-day baseline + fault window metrics
    base_times = np.arange(t0 - 3600, t0, 60.0)
    win_times = np.arange(t0, t1, 60.0)
    all_times = np.concatenate([base_times, win_times])

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(7)
    for ts in all_times:
        # inventory-db disk_usage jumps from ~40% to 99.5% starting at 14:05:00
        disk_val = 40.0 + float(rng.normal(0, 0.5))
        if ts >= fault_ts:
            disk_val = 99.5
        rows.append({"timestamp": ts, "component": "inventory-db", "kpi": "disk_usage", "value": disk_val})
        rows.append({"timestamp": ts, "component": "inventory-db", "kpi": "cpu_usage", "value": 25.0 + float(rng.normal(0, 1.0))})
        # Downstream victim latency rises 2 minutes AFTER root cause (14:07:00)
        lat_pay = 20.0 + float(rng.normal(0, 1.0)) + (450.0 if ts >= fault_ts + 120 else 0.0)
        lat_ord = 35.0 + float(rng.normal(0, 1.5)) + (520.0 if ts >= fault_ts + 120 else 0.0)
        rows.append({"timestamp": ts, "component": "payment-service", "kpi": "latency_ms", "value": lat_pay})
        rows.append({"timestamp": ts, "component": "order-service", "kpi": "latency_ms", "value": lat_ord})
        rows.append({"timestamp": ts, "component": "frontend", "kpi": "error_rate", "value": 0.01 if ts < fault_ts + 120 else 0.45})

    full_metrics = pd.DataFrame(rows)
    win_metrics = full_metrics[full_metrics["timestamp"] >= t0].copy()

    logs_df = pd.DataFrame(
        [
            {"timestamp": fault_ts, "component": "inventory-db", "level": "ERROR", "message": "IOException: No space left on device on inventory-db /var/lib/data"},
            {"timestamp": fault_ts + 15, "component": "inventory-db", "level": "ERROR", "message": "Write failed on inventory-db disk full"},
            {"timestamp": fault_ts + 120, "component": "payment-service", "level": "ERROR", "message": "Timeout calling inventory-db lock API"},
            {"timestamp": fault_ts + 130, "component": "order-service", "level": "ERROR", "message": "Upstream timeout from payment-service"},
        ]
    )

    traces_df = pd.DataFrame(
        [
            {"timestamp": fault_ts + 5, "trace_id": "tr1", "span_id": "s1", "parent_span_id": "", "caller": "entry", "callee": "frontend", "duration_ms": 620.0, "is_error": True, "status_code": "504", "operation": "POST /checkout"},
            {"timestamp": fault_ts + 5, "trace_id": "tr1", "span_id": "s2", "parent_span_id": "s1", "caller": "frontend", "callee": "order-service", "duration_ms": 590.0, "is_error": True, "status_code": "504", "operation": "CreateOrder"},
            {"timestamp": fault_ts + 5, "trace_id": "tr1", "span_id": "s3", "parent_span_id": "s2", "caller": "order-service", "callee": "payment-service", "duration_ms": 540.0, "is_error": True, "status_code": "500", "operation": "Charge"},
            {"timestamp": fault_ts + 5, "trace_id": "tr1", "span_id": "s4", "parent_span_id": "s3", "caller": "payment-service", "callee": "inventory-db", "duration_ms": 510.0, "is_error": True, "status_code": "500", "operation": "ReserveStock"},
        ]
    )

    topology = {
        "components": components,
        "hierarchy": {"services": components},
        "edges": [
            {"source": "frontend", "target": "order-service", "relation": "calls"},
            {"source": "order-service", "target": "payment-service", "relation": "calls"},
            {"source": "payment-service", "target": "inventory-db", "relation": "calls"},
        ],
        "modalities": ["metrics", "logs", "traces"],
    }

    adapter = InMemoryAdapter(
        [case],
        metrics_by_case={case.case_id: win_metrics},
        baseline_metrics_by_case={case.case_id: full_metrics},
        logs_by_case={case.case_id: logs_df},
        traces_by_case={case.case_id: traces_df},
        topology_by_case={case.case_id: topology},
        benchmark_name="openrca",
    )
    return adapter, case


@pytest.fixture
def tmp_openrca_root(tmp_path: Path) -> Path:
    """Create minimal Bank, Telecom (no logs, ms timestamps), and Market/cloudbed-1 fixtures."""
    root = tmp_path / "openrca"

    # 1. Telecom (all ms timestamps, NO logs!)
    tel_dir = root / "Telecom"
    tel_m = tel_dir / "telemetry" / "2020_04_11" / "metric"
    tel_t = tel_dir / "telemetry" / "2020_04_11" / "trace"
    tel_m.mkdir(parents=True)
    tel_t.mkdir(parents=True)

    t0 = int(to_epoch_seconds("2020-04-11 10:00:00", default_tz=UTC8))
    pd.DataFrame(
        [
            {
                "instruction": "Find the root cause between 2020-04-11 10:00:00 and 2020-04-11 10:30:00.",
                "scoring_points": (
                    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2020-04-11 10:10:00\n"
                    "The only predicted root cause component is db_003\n"
                    "The only predicted root cause reason is db_close"
                ),
                "task_index": "task_7",
            }
        ]
    ).to_csv(tel_dir / "query.csv", index=False)

    # Millisecond timestamps!
    pd.DataFrame(
        [
            {"timestamp": (t0 + i * 60) * 1000, "cmdb_id": "db_003", "kpi_name": "db_alive", "value": 1.0 if i < 10 else 0.0}
            for i in range(20)
        ]
    ).to_csv(tel_m / "metric_db.csv", index=False)

    pd.DataFrame(
        [
            {
                "start_time": (t0 + 600) * 1000,
                "trace_id": "t1",
                "span_id": "sp1",
                "parent_span": "root",
                "cmdb_id": "osb_001",
                "duration": 120.0,
                "status_code": 200,
                "dsName": "gateway",
            },
            {
                "start_time": (t0 + 601) * 1000,
                "trace_id": "t1",
                "span_id": "sp2",
                "parent_span": "sp1",
                "cmdb_id": "db_003",
                "duration": 950.0,
                "status_code": 500,
                "dsName": "query_db",
            },
        ]
    ).to_csv(tel_t / "trace_span.csv", index=False)

    # 2. Market/cloudbed-1 (s for metric/log, ms for trace)
    mkt_dir = root / "Market"
    cb_m = mkt_dir / "cloudbed-1" / "telemetry" / "2022_03_20" / "metric"
    cb_l = mkt_dir / "cloudbed-1" / "telemetry" / "2022_03_20" / "log"
    cb_t = mkt_dir / "cloudbed-1" / "telemetry" / "2022_03_20" / "trace"
    cb_m.mkdir(parents=True)
    cb_l.mkdir(parents=True)
    cb_t.mkdir(parents=True)

    m0 = int(to_epoch_seconds("2022-03-20 08:00:00", default_tz=UTC8))
    pd.DataFrame(
        [
            {
                "instruction": "Investigate cloudbed-1 from 2022-03-20 08:00:00 to 2022-03-20 08:30:00.",
                "scoring_points": (
                    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2022-03-20 08:12:00\n"
                    "The only predicted root cause component is cartservice-0\n"
                    "The only predicted root cause reason is container CPU load"
                ),
                "task_index": "task_5",
            },
            {
                "instruction": "Investigate cloudbed-1 from 2022-03-20 08:00:00 to 2022-03-20 08:30:00.",
                "scoring_points": (
                    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2022-03-20 08:15:00\n"
                    "The only predicted root cause component is checkoutservice-0\n"
                    "The only predicted root cause reason is container memory load"
                ),
                "task_index": "task_2",
            },
        ]
    ).to_csv(mkt_dir / "query.csv", index=False)

    pd.DataFrame(
        [
            {"timestamp": m0 + i * 60, "cmdb_id": "cartservice-0", "kpi_name": "container_cpu_usage", "value": (15.0 + (i % 3) * 0.5) if i < 12 else 98.0}
            for i in range(-60, 20)
        ]
    ).to_csv(cb_m / "metric_container.csv", index=False)

    pd.DataFrame(
        [
            {"timestamp": m0 + 720, "cmdb_id": "cartservice-0", "log_name": "ERROR", "value": "CPU throttling detected on cartservice-0"}
        ]
    ).to_csv(cb_l / "log_proxy.csv", index=False)

    pd.DataFrame(
        [
            {"start_time": (m0 + 725) * 1000, "trace_id": "mt1", "span_id": "ms1", "parent_span": "", "cmdb_id": "frontend-0", "duration": 300.0, "status_code": 200},
            {"start_time": (m0 + 725) * 1000, "trace_id": "mt1", "span_id": "ms2", "parent_span": "ms1", "cmdb_id": "cartservice-0", "duration": 280.0, "status_code": 500},
        ]
    ).to_csv(cb_t / "trace_span.csv", index=False)

    return root


@pytest.fixture
def tmp_rcaeval_parquet_root(tmp_path: Path) -> Path:
    """Create a HuggingFace phamquiluan/RCAEval Parquet fixture with RE2-SS, RE2-TT, and RE2-OB."""
    root = tmp_path / "rcaeval_hf"
    root.mkdir(parents=True)
    base_ts = 1700000000

    cases_meta = [
        ("RE2-SS", "re2ss_carts_cpu_1", "carts", "cpu", False),
        ("RE2-TT", "re2tt_ts-order-service_delay_1", "ts-order-service", "delay", True),
        ("RE2-OB", "re2ob_checkoutservice_mem_1", "checkoutservice", "mem", True),
    ]
    index_rows = []
    for ds, rel, svc, fault, has_traces in cases_meta:
        cdir = root / rel
        cdir.mkdir(parents=True)
        inject_ts = base_ts + 300
        (cdir / "inject_time.txt").write_text(str(inject_ts), encoding="utf-8")

        times = [base_ts + i * 30 for i in range(25)]
        pd.DataFrame(
            {
                "time": times,
                f"{svc}_cpu": [20.0 if t < inject_ts else 95.0 for t in times],
                "front-end_latency": [15.0 if t < inject_ts + 30 else 450.0 for t in times],
            }
        ).to_parquet(cdir / "metrics.parquet", index=False)

        pd.DataFrame(
            [
                {"timestamp": inject_ts + 5, "container_name": svc, "message": f"ERROR fault triggered on {svc}"},
                {"timestamp": inject_ts + 40, "container_name": "front-end", "message": f"ERROR downstream timeout from {svc}"},
            ]
        ).to_parquet(cdir / "logs.parquet", index=False)

        if has_traces:
            pd.DataFrame(
                [
                    {"startTimeMillis": (inject_ts + 10) * 1000, "traceID": "t1", "spanID": "a", "parentSpanID": "", "serviceName": "front-end", "duration": 420.0, "statusCode": 500, "operationName": "GET /"},
                    {"startTimeMillis": (inject_ts + 10) * 1000, "traceID": "t1", "spanID": "b", "parentSpanID": "a", "serviceName": svc, "duration": 400.0, "statusCode": 500, "operationName": "Handle"},
                ]
            ).to_parquet(cdir / "traces.parquet", index=False)

        index_rows.append(
            {
                "dataset": ds,
                "case": rel,
                "root_cause_service": svc,
                "fault": fault,
                "inject_time": inject_ts,
            }
        )

    pd.DataFrame(index_rows).to_parquet(root / "cases.parquet", index=False)
    return root


@pytest.fixture
def tmp_openrca2_root(tmp_path: Path) -> Path:
    """Create a minimal OpenRCA 2.0 Parquet + causal_graph.json fixture."""
    root = tmp_path / "openrca2"
    cdir = root / "TrainTicket" / "case_001"
    cdir.mkdir(parents=True)
    t0 = 1710000000

    pd.DataFrame(
        [
            {"time": t0 - 120, "service_name": "ts-seat-service", "metric": "cpu_usage", "value": 18.0},
            {"time": t0 - 60, "service_name": "ts-seat-service", "metric": "cpu_usage", "value": 19.0},
        ]
    ).to_parquet(cdir / "normal_metrics.parquet", index=False)

    pd.DataFrame(
        [
            {"time": t0 + 10, "service_name": "ts-seat-service", "metric": "cpu_usage", "value": 97.0},
            {"time": t0 + 40, "service_name": "ts-travel-service", "metric": "latency_ms", "value": 800.0},
        ]
    ).to_parquet(cdir / "abnormal_metrics.parquet", index=False)

    pd.DataFrame(
        [
            {"time": t0 + 15, "service_name": "ts-seat-service", "severity_text": "ERROR", "body": "Thread pool saturated"}
        ]
    ).to_parquet(cdir / "abnormal_logs.parquet", index=False)

    pd.DataFrame(
        [
            {"time": t0 + 15, "trace_id": "tr1", "span_id": "1", "parent_span_id": "", "service_name": "ts-travel-service", "duration_ms": 820.0, "status_code": "ERROR", "span_name": "GET /travel"},
            {"time": t0 + 15, "trace_id": "tr1", "span_id": "2", "parent_span_id": "1", "service_name": "ts-seat-service", "duration_ms": 800.0, "status_code": "ERROR", "span_name": "GET /seat"},
        ]
    ).to_parquet(cdir / "abnormal_traces.parquet", index=False)

    (cdir / "metadata.json").write_text(
        json.dumps(
            {
                "case_id": "openrca2_tt_001",
                "system": "TrainTicket",
                "root_causes": [{"service": "ts-seat-service", "fault_kind": "cpu_stress"}],
            }
        ),
        encoding="utf-8",
    )
    (cdir / "causal_graph.json").write_text(
        json.dumps(
            {
                "nodes": ["ts-seat-service", "ts-travel-service", "ts-order-service", "loadgenerator"],
                "edges": [
                    {"from": "ts-seat-service", "to": "ts-travel-service"},
                    {"from": "ts-travel-service", "to": "ts-order-service"},
                    {"from": "ts-order-service", "to": "loadgenerator"},
                ],
                "alarm_nodes": ["ts-order-service"],
            }
        ),
        encoding="utf-8",
    )
    return root
