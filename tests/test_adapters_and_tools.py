"""Tests for OpenRCA, RCAEval, and OpenRCA 2.0 adapters + all 5 standard tools."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rca_eval.adapters import (
    OpenRCA2Adapter,
    OpenRCAAdapter,
    RCAEvalAdapter,
    stratified_split_cases,
)
from rca_eval.tools import RCAToolbox, TOOL_SCHEMAS


def test_tool_schemas_have_all_five_standard_tools():
    names = [t["function"]["name"] for t in TOOL_SCHEMAS]
    assert names == [
        "list_services",
        "query_metrics",
        "query_logs",
        "query_traces",
        "get_topology",
    ]
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "parameters" in schema["function"]


def test_openrca_adapter_telecom_ms_and_missing_logs(tmp_openrca_root: Path):
    adapter = OpenRCAAdapter(tmp_openrca_root, system="Telecom")
    cases = adapter.list_cases()
    assert len(cases) == 1
    case = cases[0]
    assert case.benchmark == "openrca"
    assert case.available_modalities == ["metrics", "traces"]
    assert case.ground_truth[0].component == "db_003"
    assert case.ground_truth[0].reason == "db_close"

    # Millisecond timestamps normalized cleanly to seconds
    m_df = adapter.load_metrics(case, component="db_003", start_time=case.window_start, end_time=case.window_end)
    assert len(m_df) == 20
    assert m_df["timestamp"].max() < 1e11

    # Telecom has NO logs -> load_logs returns None; query_logs returns modality_unavailable (no crash!)
    assert adapter.load_logs(case, component="db_003") is None
    toolbox = RCAToolbox(adapter, case)
    log_rec = toolbox.execute("query_logs", {"component": "db_003"})
    assert log_rec.success is True
    log_payload = json.loads(log_rec.output)
    assert log_payload["status"] == "modality_unavailable"
    assert "No log modality" in log_payload["message"]


def test_openrca_adapter_market_cloudbed_and_stratified_split(tmp_openrca_root: Path):
    adapter = OpenRCAAdapter(tmp_openrca_root, system="Market/cloudbed-1")
    cases = adapter.list_cases()
    assert len(cases) == 2
    assert "logs" in cases[0].available_modalities

    toolbox = RCAToolbox(adapter, cases[0])
    m_rec = toolbox.execute("query_metrics", {"component": "cartservice-0"})
    m_out = json.loads(m_rec.output)
    assert m_out["status"] == "ok"
    assert m_out["kpis"][0]["kpi"] == "container_cpu_usage"
    assert m_out["kpis"][0]["max_zscore"] > 3.0
    assert m_out["kpis"][0]["onset_time"] == "2022-03-20 08:12:00"

    # Empty KPI filter returns helpful available_kpis list
    empty_rec = toolbox.execute("query_metrics", {"component": "cartservice-0", "kpi_filter": "nonexistent_kpi"})
    empty_out = json.loads(empty_rec.output)
    assert empty_out["status"] == "empty_kpi_filter"
    assert "container_cpu_usage" in empty_out["available_kpis"]

    tr, te = stratified_split_cases(cases * 3, train_ratio=0.7, seed=42)
    assert len(tr) + len(te) == 6
    assert len(tr) >= 3 and len(te) >= 1


def test_rcaeval_adapter_parquet_and_csv_and_blind_query(tmp_rcaeval_parquet_root: Path, tmp_path: Path):
    # Exclude RE2-OB (isomorphic with OpenRCA Market!)
    adapter = RCAEvalAdapter(
        tmp_rcaeval_parquet_root,
        datasets=["RE2-SS", "RE2-TT"],
        exclude_datasets=["RE2-OB"],
    )
    cases = adapter.list_cases()
    assert len(cases) == 2
    systems = {c.system for c in cases}
    assert systems == {"RE2-SS", "RE2-TT"}

    for c in cases:
        # Blind query must NEVER expose root-cause service name or raw label dir
        assert c.ground_truth[0].component not in c.query_text
        assert Path(c.metadata["case_dir"]).name not in c.query_text

    # RE2-SS has no traces -> graceful modality_unavailable
    ss_case = next(c for c in cases if c.system == "RE2-SS")
    assert "traces" not in ss_case.available_modalities
    tb_ss = RCAToolbox(adapter, ss_case)
    tr_out = json.loads(tb_ss.execute("query_traces", {"component": "carts"}).output)
    assert tr_out["status"] == "modality_unavailable"

    # RE2-TT has metrics + logs + traces
    tt_case = next(c for c in cases if c.system == "RE2-TT")
    tb_tt = RCAToolbox(adapter, tt_case)
    m_out = json.loads(tb_tt.execute("query_metrics", {"component": "ts-order-service"}).output)
    assert m_out["status"] == "ok"
    assert m_out["kpis"][0]["max_zscore"] > 3.0
    t_out = json.loads(tb_tt.execute("query_traces", {"component": "ts-order-service"}).output)
    assert t_out["status"] == "ok"
    assert len(t_out["edges"]) == 1

    # Also test Zenodo CSV layout
    csv_root = tmp_path / "rcaeval_csv"
    cdir = csv_root / "re2ss_orders_mem_1"
    cdir.mkdir(parents=True)
    (cdir / "inject_time.txt").write_text("1700000300", encoding="utf-8")
    pd.DataFrame(
        {"time": [1700000000, 1700000100, 1700000360], "orders_mem": [10.0, 11.0, 99.0]}
    ).to_csv(cdir / "data.csv", index=False)
    csv_adapter = RCAEvalAdapter(csv_root)
    csv_cases = csv_adapter.list_cases()
    assert len(csv_cases) == 1
    assert csv_cases[0].ground_truth[0].component == "orders"


def test_openrca2_adapter_loads_parquet_and_causal_graph(tmp_openrca2_root: Path):
    adapter = OpenRCA2Adapter(tmp_openrca2_root)
    cases = adapter.list_cases()
    assert len(cases) == 1
    c = cases[0]
    assert c.benchmark == "openrca2"
    assert c.system == "TrainTicket"
    assert c.causal_graph is not None
    assert "ts-seat-service" in c.causal_graph.nodes
    assert ("ts-seat-service", "ts-travel-service") in c.causal_graph.edges

    tb = RCAToolbox(adapter, c)
    ls_out = json.loads(tb.execute("list_services", {}).output)
    assert "ts-seat-service" in ls_out["candidate_components"]
    topo_out = json.loads(tb.execute("get_topology", {"component": "ts-seat-service"}).output)
    assert "ts-travel-service" in topo_out["neighbors"]


def test_toolbox_all_five_tools_on_synthetic_incident(synthetic_incident_adapter):
    adapter, case = synthetic_incident_adapter
    tb = RCAToolbox(adapter, case)

    s_out = json.loads(tb.execute("list_services", {}).output)
    assert s_out["num_components"] == 4

    m_out = json.loads(tb.execute("query_metrics", {"component": "inventory-db"}).output)
    assert m_out["status"] == "ok"
    assert m_out["kpis"][0]["kpi"] == "disk_usage"
    assert m_out["kpis"][0]["onset_time"] == "2025-05-01 14:05:00"
    assert len(m_out["kpis"][0]["series"]) <= 10

    l_out = json.loads(tb.execute("query_logs", {"component": "inventory-db", "keyword": "space"}).output)
    assert l_out["status"] == "ok"
    assert l_out["error_warn_count"] == 1

    tr_out = json.loads(tb.execute("query_traces", {"component": "payment-service", "direction": "downstream"}).output)
    assert tr_out["status"] == "ok"
    assert tr_out["edges"][0]["callee"] == "inventory-db"
    assert tr_out["edges"][0]["error_rate"] == 1.0

    topo_out = json.loads(tb.execute("get_topology", {"component": "order-service"}).output)
    assert set(topo_out["neighbors"]) == {"frontend", "payment-service"}


def test_real_dataset_schemas_market_cloudbeds_telecom_and_ops_lite(tmp_path: Path):
    """Verify multi-cloudbed OpenRCA Market, Telecom ms/span, and OpenRCA 2.0 Parquet schemas."""
    # 1. OpenRCA Market split into cloudbed-1/query.csv + cloudbed-2/query.csv (NO top-level query.csv!)
    #    plus node-6.shippingservice-1 prefix stripping & pod_to_node topology!
    mkt = tmp_path / "cdreetz_openrca" / "Market"
    for cb, comp, date_str, dt_str in (
        ("cloudbed-1", "shippingservice-1", "2022_03_20", "2022-03-20 08:10:00"),
        ("cloudbed-2", "adservice2-0", "2022_03_21", "2022-03-21 09:10:00"),
    ):
        cb_dir = mkt / cb
        m_dir = cb_dir / "telemetry" / date_str / "metric"
        m_dir.mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "instruction": f"Investigate from {dt_str[:10]} {dt_str[11:13]}:00:00 to {dt_str[:10]} {dt_str[11:13]}:30:00.",
                    "scoring_points": (
                        f"The only root cause occurrence time is within 1 minutes (i.e., <=1min) of {dt_str}\n"
                        f"The only predicted root cause component is {comp}\n"
                        "The only predicted root cause reason is container CPU load"
                    ),
                    "task_index": "task_7",
                }
            ]
        ).to_csv(cb_dir / "query.csv", index=False)

        from rca_eval.timeutil import UTC8, to_epoch_seconds

        t0 = int(to_epoch_seconds(f"{dt_str[:10]} {dt_str[11:13]}:00:00", default_tz=UTC8))
        pd.DataFrame(
            [
                {
                    "timestamp": t0 + i * 60,
                    "cmdb_id": f"node-6.{comp}",
                    "kpi_name": "container_cpu_usage",
                    "value": (10.0 + (i % 2) * 0.2) if i < 10 else 99.0,
                }
                for i in range(-30, 20)
            ]
        ).to_csv(m_dir / "metric_container.csv", index=False)

    mkt_adapter = OpenRCAAdapter(tmp_path / "cdreetz_openrca", system="Market")
    mkt_cases = mkt_adapter.list_cases()
    assert len(mkt_cases) == 2
    assert {c.metadata["cloudbed"] for c in mkt_cases} == {"cloudbed-1", "cloudbed-2"}

    # Query shippingservice-1 (stripped from node-6.shippingservice-1) and check pod_to_node!
    c_cb1 = next(c for c in mkt_cases if c.metadata["cloudbed"] == "cloudbed-1")
    tb_mkt = RCAToolbox(mkt_adapter, c_cb1)
    m_res = json.loads(tb_mkt.execute("query_metrics", {"component": "shippingservice-1"}).output)
    assert m_res["status"] == "ok"
    assert m_res["kpis"][0]["max_zscore"] > 3.0
    topo_mkt = mkt_adapter.load_topology(c_cb1)
    assert topo_mkt["hierarchy"]["pod_to_node"]["shippingservice-1"] == "node-6"

    # 2. Telecom real schema: metric column 'name', trace columns startTime/elapsedTime/success/traceId/id/pid
    tel = tmp_path / "cdreetz_openrca" / "Telecom"
    tm = tel / "telemetry" / "2020_04_11" / "metric"
    tt = tel / "telemetry" / "2020_04_11" / "trace"
    tm.mkdir(parents=True)
    tt.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "instruction": "Find failure from 2020-04-11 10:00:00 to 2020-04-11 10:30:00.",
                "scoring_points": (
                    "The only predicted root cause component is docker_005\n"
                    "The only predicted root cause reason is CPU fault"
                ),
                "task_index": "task_4",
            }
        ]
    ).to_csv(tel / "query.csv", index=False)
    t_tel = int(to_epoch_seconds("2020-04-11 10:00:00", default_tz=UTC8))
    pd.DataFrame(
        [{"timestamp": (t_tel + i * 60) * 1000, "cmdb_id": "docker_005", "name": "system.cpu.pct", "value": 10.0 if i < 10 else 95.0} for i in range(-20, 20)]
    ).to_csv(tm / "metric_container.csv", index=False)
    pd.DataFrame(
        [
            {"startTime": (t_tel + 600) * 1000, "elapsedTime": 50.0, "success": True, "traceId": "tr1", "id": "s1", "pid": "0", "cmdb_id": "osb_001", "dsName": "gw", "serviceName": "osb"},
            {"startTime": (t_tel + 600) * 1000, "elapsedTime": 900.0, "success": False, "traceId": "tr1", "id": "s2", "pid": "s1", "cmdb_id": "docker_005", "dsName": "op", "serviceName": "svc"},
        ]
    ).to_csv(tt / "trace_span.csv", index=False)

    tel_adapter = OpenRCAAdapter(tmp_path / "cdreetz_openrca", system="Telecom")
    tel_case = tel_adapter.list_cases()[0]
    assert "CPU fault" in tel_case.candidate_reasons
    tb_tel = RCAToolbox(tel_adapter, tel_case)
    assert json.loads(tb_tel.execute("query_metrics", {"component": "docker_005"}).output)["status"] == "ok"
    tel_tr = json.loads(tb_tel.execute("query_traces", {"component": "docker_005"}).output)
    assert tel_tr["status"] == "ok"
    assert tel_tr["edges"][0]["caller"] == "osb_001"
    assert tel_tr["edges"][0]["error_rate"] == 1.0

    # 3. OpenRCA 2.0 (anon-ops/ops-lite) schema: label.json + env.json + causal_graph.json (service|profile) + attr.status_code
    ops_dir = tmp_path / "ops_lite" / "hs_case_01"
    ops_dir.mkdir(parents=True)
    (ops_dir / "env.json").write_text(
        json.dumps({"NORMAL_START": "1710000000", "NORMAL_END": "1710000300", "ABNORMAL_START": "1710000300", "ABNORMAL_END": "1710000600"}),
        encoding="utf-8",
    )
    (ops_dir / "label.json").write_text(
        json.dumps(
            {
                "case": "hs_case_01",
                "system": "hs",
                "faults": [{"service": "profile", "chaos_type": "CPUStress"}],
                "service_edges": [["profile", "frontend"]],
            }
        ),
        encoding="utf-8",
    )
    (ops_dir / "causal_graph.json").write_text(
        json.dumps(
            {
                "nodes": [{"component": "service|profile"}, {"component": "service|frontend"}],
                "edges": [{"source": "service|profile", "target": "service|frontend"}],
                "root_causes": [{"component": "service|profile"}],
                "alarm_nodes": [{"component": "service|frontend"}],
                "component_to_service": {"service|profile": "profile", "service|frontend": "frontend"},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame([{"time": 1710000360, "metric": "cpu", "value": 98.0, "service_name": "profile"}]).to_parquet(
        ops_dir / "abnormal_metrics.parquet", index=False
    )
    pd.DataFrame([{"time": 1710000365, "level": "ERROR", "service_name": "profile", "message": "CPU stalled"}]).to_parquet(
        ops_dir / "abnormal_logs.parquet", index=False
    )
    pd.DataFrame(
        [
            {"time": 1710000365, "trace_id": "t1", "span_id": "1", "parent_span_id": "", "span_name": "GET", "service_name": "frontend", "duration": 600.0, "attr.status_code": "ERROR"},
            {"time": 1710000365, "trace_id": "t1", "span_id": "2", "parent_span_id": "1", "span_name": "GetProfile", "service_name": "profile", "duration": 580.0, "attr.status_code": "ERROR"},
        ]
    ).to_parquet(ops_dir / "abnormal_traces.parquet", index=False)

    ops_adapter = OpenRCA2Adapter(tmp_path / "ops_lite")
    ops_cases = ops_adapter.list_cases()
    assert len(ops_cases) == 1
    oc = ops_cases[0]
    assert oc.case_id == "hs_case_01"
    assert oc.system == "hs"
    assert oc.ground_truth[0].component == "profile"
    assert oc.causal_graph is not None
    assert set(oc.causal_graph.nodes) == {"profile", "frontend"}
    assert ("profile", "frontend") in oc.causal_graph.edges
    ops_tr = ops_adapter.load_traces(oc, component="profile")
    assert ops_tr is not None and bool(ops_tr["is_error"].all())


def test_large_trace_window_prefilter_and_topology_cache(tmp_path: Path):
    """Verify RCAEval large-trace pre-filtering (>threshold) and cached vectorized topology."""
    root = tmp_path / "rcaeval_big_trace"
    cdir = root / "re2tt_ts-order-service_delay_1"
    cdir.mkdir(parents=True)
    inject_ts = 1700001000
    (cdir / "inject_time.txt").write_text(str(inject_ts), encoding="utf-8")

    times = [inject_ts - 600 + i * 60 for i in range(25)]
    pd.DataFrame(
        {"time": times, "ts-order-service_cpu": [15.0 if t < inject_ts else 90.0 for t in times]}
    ).to_parquet(cdir / "metrics.parquet", index=False)

    # 20 out-of-window noise spans + 2 in-window spans; set threshold=5 to exercise pre-filter!
    span_rows = [
        {
            "startTimeMillis": (inject_ts - 5000 + i) * 1000,
            "traceID": f"old_{i}",
            "spanID": f"os_{i}",
            "parentSpanID": "",
            "serviceName": "noise-svc",
            "duration": 10.0,
            "statusCode": 200,
            "operationName": "noop",
        }
        for i in range(20)
    ]
    span_rows.extend(
        [
            {
                "startTimeMillis": (inject_ts + 20) * 1000,
                "traceID": "live_1",
                "spanID": "s_parent",
                "parentSpanID": "",
                "serviceName": "front-end",
                "duration": 420.0,
                "statusCode": 500,
                "operationName": "GET /order",
            },
            {
                "startTimeMillis": (inject_ts + 20) * 1000,
                "traceID": "live_1",
                "spanID": "s_child",
                "parentSpanID": "s_parent",
                "serviceName": "ts-order-service",
                "duration": 400.0,
                "statusCode": 500,
                "operationName": "Create",
            },
        ]
    )
    pd.DataFrame(span_rows).to_parquet(cdir / "traces.parquet", index=False)

    adapter = RCAEvalAdapter(root, large_trace_threshold=5)
    case = adapter.list_cases()[0]
    tr = adapter.load_traces(case)
    assert tr is not None
    assert len(tr) == 2  # 20 far-outside-window spans pruned before parent-span dict build!
    assert set(tr["callee"]) == {"front-end", "ts-order-service"}

    topo1 = adapter.load_topology(case)
    assert case.case_id in adapter._topology_cache
    assert {"source": "front-end", "target": "ts-order-service", "relation": "calls"} in topo1["edges"]
    # Second call hits cache and returns equivalent copy
    topo2 = adapter.load_topology(case)
    assert topo2 == topo1
    topo1["components"].append("mutated")
    assert "mutated" not in adapter.load_topology(case)["components"]


def test_openrca_market_metric_mesh_normalization_and_tool_output_truncation(tmp_path: Path):
    """Istio metric_mesh edge-pair cmdb_ids collapse onto real pods and tool outputs obey max_output_chars."""
    from rca_eval.timeutil import UTC8, to_epoch_seconds

    root = tmp_path / "openrca_mesh"
    cb_dir = root / "Market" / "cloudbed-1"
    m_dir = cb_dir / "telemetry" / "2022_03_20" / "metric"
    m_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "instruction": "Investigate from 2022-03-20 08:00:00 to 2022-03-20 08:30:00.",
                "scoring_points": (
                    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2022-03-20 08:10:00\n"
                    "The only predicted root cause component is adservice-0\n"
                    "The only predicted root cause reason is container network latency"
                ),
                "task_index": "task_7",
            }
        ]
    ).to_csv(cb_dir / "query.csv", index=False)

    t0 = int(to_epoch_seconds("2022-03-20 08:00:00", default_tz=UTC8))
    rows = []
    for i in range(-20, 20):
        rows.append(
            {
                "timestamp": t0 + i * 60,
                "cmdb_id": "adservice-0.destination.frontend.adservice",
                "kpi_name": "istio_request_duration_ms",
                "value": 12.0 if i < 10 else 850.0,
            }
        )
        rows.append(
            {
                "timestamp": t0 + i * 60,
                "cmdb_id": "shippingservice2-0.source.shippingservice2.jaeger-collector",
                "kpi_name": "istio_requests_total",
                "value": 50.0 + (i % 2),
            }
        )
    pd.DataFrame(rows).to_csv(m_dir / "metric_mesh.csv", index=False)

    adapter = OpenRCAAdapter(root, system="Market")
    case = adapter.list_cases()[0]
    tb = RCAToolbox(adapter, case)

    # 1. list_services & topology must contain ONLY real pods/services, ZERO '.source.' / '.destination.' entries!
    ls = json.loads(tb.execute("list_services", {}).output)
    assert "adservice-0" in ls["candidate_components"]
    assert "shippingservice2-0" in ls["candidate_components"]
    assert all(".source." not in c and ".destination." not in c for c in ls["candidate_components"])

    # 2. Mesh KPIs remain fully queryable on the pod under mesh.<rest>:<kpi>
    m_out = json.loads(tb.execute("query_metrics", {"component": "adservice-0"}).output)
    assert m_out["status"] == "ok"
    assert m_out["kpis"][0]["kpi"] == "mesh.destination.frontend.adservice:istio_request_duration_ms"
    assert m_out["kpis"][0]["max_zscore"] > 3.0

    # 3. Safety truncation enforces max_output_chars cleanly
    tb_capped = RCAToolbox(adapter, case, max_output_chars=180)
    capped_rec = tb_capped.execute("query_metrics", {"component": "adservice-0"})
    assert capped_rec.success is True
    assert len(capped_rec.output) <= 180
    assert "[truncated to 180 chars]" in capped_rec.output


def test_openrca_english_month_time_windows_and_no_gt_leakage(tmp_path: Path):
    """Parse real OpenRCA English-month windows (incl. cross-midnight) and reject unparseable queries."""
    import pytest
    from rca_eval.timeutil import UTC8, format_timestamp, parse_openrca_time_window

    samples = [
        ("On March 20, 2022, from 09:00 to 09:30, a fault occurred.", "2022-03-20 09:00:00", "2022-03-20 09:30:00"),
        ("On March 4, 2021, between 18:00 and 18:30, checkout failed.", "2021-03-04 18:00:00", "2021-03-04 18:30:00"),
        ("April 11, 2020, from 00:00 to 00:30, check Telecom.", "2020-04-11 00:00:00", "2020-04-11 00:30:00"),
        ("On 20 Mar 2022 from 23:30 to 00:00 (cross-midnight).", "2022-03-20 23:30:00", "2022-03-21 00:00:00"),
    ]
    for text, exp_s, exp_e in samples:
        ws, we = parse_openrca_time_window(text, default_tz=UTC8)
        assert ws is not None and we is not None
        assert format_timestamp(ws, tz=UTC8) == exp_s
        assert format_timestamp(we, tz=UTC8) == exp_e

    # Unparseable instruction MUST raise ValueError (never fall back to GT occurrence_datetime or 1970!)
    bad_root = tmp_path / "bad_openrca" / "Bank"
    bad_root.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "instruction": "A failure happened sometime today without any timestamps.",
                "scoring_points": (
                    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 18:12:34\n"
                    "The only predicted root cause component is Tomcat01"
                ),
                "task_index": "task_1",
            }
        ]
    ).to_csv(bad_root / "query.csv", index=False)

    adapter = OpenRCAAdapter(tmp_path / "bad_openrca", system="Bank")
    with pytest.raises(ValueError, match="Failed to parse OpenRCA time window"):
        adapter.list_cases()


def test_openrca_day_topology_cache_and_o1_component_indexes(tmp_openrca_root: Path):
    """Multiple cases on the same day share one topology cache entry and use O(1) component indexes."""
    adapter = OpenRCAAdapter(tmp_openrca_root, system="Market/cloudbed-1")
    cases = adapter.list_cases()
    assert len(cases) == 2

    t0 = adapter.load_topology(cases[0])
    t1 = adapter.load_topology(cases[1])
    assert t0 == t1
    # Both cases on 2022_03_20 share a single day-level cache entry!
    assert len(adapter._day_topology_cache) == 1

    # O(1) case-insensitive indexed lookup across metrics, logs, and traces
    m_sub = adapter.load_metrics(cases[0], component="CARTSERVICE-0")
    assert len(m_sub) > 0
    assert adapter.load_metrics(cases[0], component="nonexistent-pod").empty
    l_sub = adapter.load_logs(cases[0], component="CARTSERVICE-0")
    assert l_sub is not None and len(l_sub) == 1
    tr_sub = adapter.load_traces(cases[0], component="FRONTEND-0")
    assert tr_sub is not None and len(tr_sub) == 2  # both callee (entry->frontend-0) and caller (frontend-0->cartservice-0)

