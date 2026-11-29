"""Published strong baselines encapsulated over the unified adapter interface:

1. ``OpenRCAAgentBaseline``: Planner-Executor baseline reproducing the official OpenRCA
   RCA-Agent reasoning loop (Planner proposes diagnostic steps -> Executor inspects
   telemetry -> Planner synthesizes final structured diagnosis).
2. ``EviRCABaseline``: Reproduces the EviRCA two-stage architecture (arXiv:2609.19825):
   - Stage 1 (``DeterministicEvidenceExtractor``): Four-shape time-series classification
     (``dead``, ``saturated``, ``low_baseline``, ``normal``), sustained anomaly detection,
     multimodal evidence cards (metrics + log bursts + trace latency/error anomalies),
     pod->service / pod->node topology rollup, and sub-threshold ``weak_leads`` safety net;
   - Stage 2 (L2 read-only tool reasoner over evidence cards, with deterministic top-N
     fallback when ``llm_client=None``).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from rca_eval.adapters.base import BaseBenchmarkAdapter
from rca_eval.agents.llm_client import (
    LLMClient,
    strip_thinking_tags,
    trim_messages_to_char_budget,
)
from rca_eval.agents.react_agent import (
    build_user_prompt,
    parse_decision_output,
    parse_text_tool_calls,
)
from rca_eval.evaluators.openrca_scorer import format_openrca_prediction
from rca_eval.schema import AgentTrajectory, DecisionOutput, RCACase, RootCauseItem, ToolCallRecord
from rca_eval.timeutil import UTC8, format_timestamp
from rca_eval.tools import RCAToolbox

# ======================================================================
# Baseline 1: OpenRCA Official Planner-Executor (RCA-Agent) Logic
# ======================================================================

_PLANNER_SYSTEM = (
    "You are the Controller/Planner of an OpenRCA Planner-Executor agent. "
    "On each turn, review the investigation history and either:\n"
    "1. Emit a concise execution instruction prefixed with 'EXEC:' naming which component "
    "and modality (metrics/logs/traces/topology) the Executor should inspect next; OR\n"
    "2. Once evidence is sufficient, emit 'FINAL:' followed by the exact JSON root-cause answer."
)

_EXECUTOR_SYSTEM = (
    "You are the Telemetry Executor of an OpenRCA Planner-Executor agent. "
    "Carry out the Planner's single instruction using ONLY the provided read-only tools, "
    "then summarize the quantitative findings concisely (component, KPI/log/trace anomaly, onset time)."
)


class OpenRCAAgentBaseline:
    """Baseline 1: OpenRCA Planner-Executor architecture running over the unified 5-tool interface."""

    agent_name = "baseline_openrca_planner_executor"

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_plan_rounds: int = 6,
        max_exec_steps_per_round: int = 3,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_context_chars: int = 22000,
    ) -> None:
        self.llm = llm_client
        self.max_plan_rounds = int(max_plan_rounds)
        self.max_exec_steps_per_round = int(max_exec_steps_per_round)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_context_chars = int(max_context_chars)

    def run_case(
        self,
        adapter: BaseBenchmarkAdapter,
        case: RCACase,
        *,
        seed: int = 0,
    ) -> AgentTrajectory:
        t0 = time.perf_counter()
        toolbox = RCAToolbox(adapter, case)
        evidence_steps: list[ToolCallRecord] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        # Step 0: always surface system services to the planner
        init_rec = toolbox.execute("list_services", {})
        evidence_steps.append(init_rec)

        planner_messages: list[dict[str, Any]] = [
            {"role": "system", "content": _PLANNER_SYSTEM},
            {
                "role": "user",
                "content": build_user_prompt(case)
                + f"\n\nInitial service inventory:\n{init_rec.output}",
            },
        ]

        final_raw = ""
        for _ in range(self.max_plan_rounds):
            p_resp = self.llm.chat(
                trim_messages_to_char_budget(
                    planner_messages, max_context_chars=self.max_context_chars
                ),
                tools=None,
                temperature=self.temperature,
                seed=seed,
                max_tokens=self.max_tokens,
            )
            for k in usage_totals:
                usage_totals[k] += int(p_resp.usage.get(k, 0))

            plan_text = strip_thinking_tags(p_resp.content)
            planner_messages.append({"role": "assistant", "content": plan_text})

            if "FINAL:" in plan_text or (
                "EXEC:" not in plan_text and ("root_causes" in plan_text or "root cause" in plan_text)
            ):
                final_raw = plan_text.split("FINAL:", 1)[-1].strip()
                break

            exec_instruction = plan_text.split("EXEC:", 1)[-1].strip()
            exec_messages: list[dict[str, Any]] = [
                {"role": "system", "content": _EXECUTOR_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Incident window (UTC+8): {format_timestamp(case.window_start, tz=UTC8)} "
                        f"to {format_timestamp(case.window_end, tz=UTC8)}.\n"
                        f"Planner instruction: {exec_instruction}"
                    ),
                },
            ]

            exec_summary = ""
            for _ in range(self.max_exec_steps_per_round):
                e_resp = self.llm.chat(
                    trim_messages_to_char_budget(
                        exec_messages, max_context_chars=self.max_context_chars
                    ),
                    tools=toolbox.tool_schemas,
                    temperature=self.temperature,
                    seed=seed,
                    max_tokens=self.max_tokens,
                )
                for k in usage_totals:
                    usage_totals[k] += int(e_resp.usage.get(k, 0))

                calls = e_resp.tool_calls or parse_text_tool_calls(e_resp.content)
                if not calls:
                    exec_summary = e_resp.content
                    break
                exec_messages.append(
                    {
                        "role": "assistant",
                        "content": e_resp.content or "",
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": json.dumps(c.arguments, ensure_ascii=False),
                                },
                            }
                            for c in calls
                        ],
                    }
                )
                for c in calls:
                    rec = toolbox.execute(c.name, c.arguments)
                    evidence_steps.append(rec)
                    exec_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c.id,
                            "name": c.name,
                            "content": rec.output,
                        }
                    )
                    exec_summary = rec.output

            planner_messages.append(
                {"role": "user", "content": f"Executor observation:\n{exec_summary}"}
            )

        if not final_raw:
            planner_messages.append(
                {
                    "role": "user",
                    "content": "Budget reached. Emit FINAL: followed by the required JSON root-cause output.",
                }
            )
            p_resp = self.llm.chat(
                trim_messages_to_char_budget(
                    planner_messages, max_context_chars=self.max_context_chars
                ),
                tools=None,
                temperature=self.temperature,
                seed=seed,
                max_tokens=self.max_tokens,
            )
            for k in usage_totals:
                usage_totals[k] += int(p_resp.usage.get(k, 0))
            final_raw = strip_thinking_tags(p_resp.content).split("FINAL:", 1)[-1].strip()

        decision = parse_decision_output(final_raw, case)
        return AgentTrajectory(
            case_id=case.case_id,
            benchmark=case.benchmark,
            system=case.system,
            agent_name=self.agent_name,
            model_name=getattr(self.llm, "model", "unknown"),
            seed=seed,
            evidence_steps=evidence_steps,
            decision_output=decision,
            messages=planner_messages,
            usage=usage_totals,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
        )


# ======================================================================
# Baseline 2: EviRCA Deterministic 4-Shape Detector + L2 Reasoner
# ======================================================================


def classify_series_shape(baseline_values: np.ndarray) -> str:
    """Classify a full-day / pre-fault KPI series into EviRCA's four distribution shapes.

    Shapes (EviRCA Section III-B):
    - ``dead``: effectively zero variance (carries no signal);
    - ``saturated``: persistently pinned near the top of its range (q10 >= 0.95 * max);
    - ``low_baseline``: rests near zero with sparse spikes (median near 0, q90 small);
    - ``normal``: well-behaved series suitable for sustained robust-band excursion detection.
    """
    vals = np.asarray(baseline_values, dtype="float64")
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return "dead"

    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    span = vmax - vmin
    if span <= 1e-9 or float(np.std(vals)) <= 1e-9:
        return "dead"

    q10, q50, q90 = np.percentile(vals, [10, 50, 90])
    if vmax > 0 and q10 >= 0.95 * vmax and (vmax - q10) <= 0.05 * max(abs(vmax), 1.0):
        return "saturated"

    if abs(q50) <= 1e-4 * max(abs(vmax), 1.0) and abs(q90) <= 0.1 * max(abs(vmax), 1.0):
        return "low_baseline"

    return "normal"


def _infer_resource_type(kpi_name: str) -> str:
    low = kpi_name.lower()
    if "cpu" in low:
        return "cpu"
    if "mem" in low or "jvm" in low or "heap" in low or "gc" in low or "oom" in low:
        return "memory"
    if "disk" in low or "io" in low or "fs" in low:
        return "disk"
    if any(k in low for k in ("net", "tcp", "socket", "loss", "packet", "retrans", "rx", "tx")):
        return "network"
    if any(k in low for k in ("lat", "mrt", "duration", "delay", "timeout", "rt")):
        return "latency"
    return "application"


def _coarse_reasons_for_resource(
    resource_type: str, candidate_reasons: list[str]
) -> list[str]:
    if not candidate_reasons:
        return [resource_type]
    keywords: dict[str, tuple[str, ...]] = {
        "cpu": ("cpu",),
        "memory": ("mem", "memory", "oom", "jvm"),
        "disk": ("disk", "io", "read", "write"),
        "network": ("net", "network", "loss", "delay", "latency", "socket", "retrans", "corrupt"),
        "latency": ("latency", "delay", "network", "cpu", "io"),
        "application": ("process", "termination", "db_close", "error"),
    }
    kws = keywords.get(resource_type, (resource_type,))
    matched = [r for r in candidate_reasons if any(k in r.lower() for k in kws)]
    return matched if matched else candidate_reasons[:3]


@dataclass
class EvidenceCard:
    """Compact multimodal evidence card produced by EviRCA Stage 1."""

    component: str
    resource_type: str
    modality: str  # "metric" | "log" | "trace" | "rollup"
    shape: str
    onset_time: str
    onset_epoch: float
    severity_score: float
    supporting_kpis: list[str] = field(default_factory=list)
    coarse_reasons: list[str] = field(default_factory=list)
    summary: str = ""
    is_strict: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DeterministicEvidenceExtractor:
    """EviRCA Stage 1: shape-aware metric detection + log burst + trace anomalies + rollup + weak leads."""

    def __init__(
        self,
        *,
        z_threshold: float = 3.5,
        min_sustained_samples: int = 2,
        low_baseline_abs_floor: float = 1.0,
    ) -> None:
        self.z_threshold = float(z_threshold)
        self.min_sustained_samples = int(min_sustained_samples)
        self.low_baseline_abs_floor = float(low_baseline_abs_floor)

    def extract(
        self, adapter: BaseBenchmarkAdapter, case: RCACase
    ) -> dict[str, list[EvidenceCard]]:
        strict_cards: list[EvidenceCard] = []
        weak_leads: list[EvidenceCard] = []

        # 1. Metric evidence (shape-aware detection)
        win_m = adapter.load_metrics(case, start_time=case.window_start, end_time=case.window_end)
        base_m = adapter.load_baseline_metrics(case)

        if not win_m.empty:
            base_groups: dict[tuple[str, str], np.ndarray] = {}
            if not base_m.empty:
                for (comp, kpi), bgrp in base_m.groupby(["component", "kpi"]):
                    base_groups[(str(comp), str(kpi))] = bgrp["value"].to_numpy(dtype="float64")

            comp_res_best: dict[tuple[str, str], EvidenceCard] = {}
            for (comp, kpi), grp in win_m.groupby(["component", "kpi"]):
                grp_s = grp.sort_values("timestamp")
                ts_arr = grp_s["timestamp"].to_numpy(dtype="float64")
                vals = grp_s["value"].to_numpy(dtype="float64")
                bvals = base_groups.get((str(comp), str(kpi)), vals)
                shape = classify_series_shape(bvals)
                res_type = _infer_resource_type(str(kpi))

                if shape == "dead":
                    continue
                if shape == "saturated":
                    # Saturated series routed to weak_leads fallback per EviRCA Sec III-B
                    card = EvidenceCard(
                        component=str(comp),
                        resource_type=res_type,
                        modality="metric",
                        shape=shape,
                        onset_time=format_timestamp(float(ts_arr[0]), tz=UTC8),
                        onset_epoch=float(ts_arr[0]),
                        severity_score=1.5,
                        supporting_kpis=[str(kpi)],
                        coarse_reasons=_coarse_reasons_for_resource(
                            res_type, case.candidate_reasons
                        ),
                        summary=f"Saturated KPI {kpi} pinned near max={float(np.max(vals)):.3f}.",
                        is_strict=False,
                    )
                    weak_leads.append(card)
                    continue

                b_med = float(np.median(bvals))
                mad = float(np.median(np.abs(bvals - b_med)))
                b_std = max(1.4826 * mad, float(np.std(bvals)) * 0.5, 1e-6)
                z = np.abs(vals - b_med) / b_std
                if shape == "low_baseline":
                    abs_ok = np.abs(vals - b_med) >= self.low_baseline_abs_floor
                    breach = (z >= self.z_threshold) & abs_ok
                else:
                    breach = z >= self.z_threshold

                # Sustained consecutive sample check
                sustained_idx: Optional[int] = None
                run_len = 0
                for idx, flag in enumerate(breach):
                    if flag:
                        run_len += 1
                        if run_len >= self.min_sustained_samples:
                            sustained_idx = idx - self.min_sustained_samples + 1
                            break
                    else:
                        run_len = 0

                max_z = float(np.max(z))
                is_strict = sustained_idx is not None
                onset_i = sustained_idx if sustained_idx is not None else int(np.argmax(z))
                onset_ts = float(ts_arr[onset_i])

                card = EvidenceCard(
                    component=str(comp),
                    resource_type=res_type,
                    modality="metric",
                    shape=shape,
                    onset_time=format_timestamp(onset_ts, tz=UTC8),
                    onset_epoch=onset_ts,
                    severity_score=round(max_z, 3),
                    supporting_kpis=[str(kpi)],
                    coarse_reasons=_coarse_reasons_for_resource(
                        res_type, case.candidate_reasons
                    ),
                    summary=(
                        f"KPI {kpi} ({shape}) breached baseline={b_med:.3f}±{b_std:.3f} "
                        f"with max_z={max_z:.2f}, peak={float(np.max(vals)):.3f}."
                    ),
                    is_strict=is_strict,
                )

                key = (str(comp), res_type)
                if is_strict:
                    prev = comp_res_best.get(key)
                    if prev is None:
                        comp_res_best[key] = card
                    else:
                        prev.supporting_kpis.append(str(kpi))
                        if card.severity_score > prev.severity_score:
                            prev.severity_score = card.severity_score
                            prev.summary = card.summary
                        if card.onset_epoch < prev.onset_epoch:
                            prev.onset_epoch = card.onset_epoch
                            prev.onset_time = card.onset_time
                elif max_z >= 1.5:
                    weak_leads.append(card)

            strict_cards.extend(comp_res_best.values())

        # 2. Log burst evidence (e.g., GC/OOM or ERROR burst)
        logs_df = adapter.load_logs(case, start_time=case.window_start, end_time=case.window_end)
        if logs_df is not None and not logs_df.empty:
            for comp, grp in logs_df.groupby("component"):
                msgs = grp["message"].astype(str)
                lvls = grp["level"].astype(str).str.upper()
                err_mask = lvls.str.contains("ERR|FATAL|CRIT", regex=True) | msgs.str.upper().str.contains(
                    "ERROR|EXCEPTION|OOM|OUTOFMEMORY|FULL GC|DISK FULL|TIMEOUT", regex=True
                )
                err_grp = grp[err_mask].sort_values("timestamp")
                if len(err_grp) >= 2:
                    all_err_text = " ".join(err_grp["message"].astype(str).tolist()).upper()
                    if any(k in all_err_text for k in ("OOM", "OUTOFMEMORY", "GC", "HEAP")):
                        rtype = "memory"
                    elif any(k in all_err_text for k in ("DISK", "NO SPACE", "IOEXCEPTION")):
                        rtype = "disk"
                    elif any(k in all_err_text for k in ("TIMEOUT", "CONNECTION", "RESET")):
                        rtype = "network"
                    else:
                        rtype = "application"
                    onset_ts = float(err_grp["timestamp"].iloc[0])
                    strict_cards.append(
                        EvidenceCard(
                            component=str(comp),
                            resource_type=rtype,
                            modality="log",
                            shape="burst",
                            onset_time=format_timestamp(onset_ts, tz=UTC8),
                            onset_epoch=onset_ts,
                            severity_score=round(min(50.0, 3.0 + float(len(err_grp))), 3),
                            supporting_kpis=["log_error_burst"],
                            coarse_reasons=_coarse_reasons_for_resource(
                                rtype, case.candidate_reasons
                            ),
                            summary=f"{len(err_grp)} error/critical log lines; sample: {str(err_grp['message'].iloc[0])[:120]}",
                            is_strict=True,
                        )
                    )

        # 3. Trace latency / failure evidence
        traces_df = adapter.load_traces(
            case, start_time=case.window_start, end_time=case.window_end
        )
        if traces_df is not None and not traces_df.empty:
            global_p90 = float(np.percentile(traces_df["duration_ms"].to_numpy(dtype="float64"), 90))
            for callee, grp in traces_df.groupby("callee"):
                durs = grp["duration_ms"].to_numpy(dtype="float64")
                errs = grp["is_error"].to_numpy(dtype=bool)
                err_rate = float(np.mean(errs))
                p95 = float(np.percentile(durs, 95))
                if err_rate >= 0.1 or (p95 >= max(200.0, global_p90 * 1.5)):
                    anom = grp[errs | (grp["duration_ms"] >= p95 * 0.8)].sort_values("timestamp")
                    onset_ts = float(anom["timestamp"].iloc[0]) if not anom.empty else case.window_start
                    strict_cards.append(
                        EvidenceCard(
                            component=str(callee),
                            resource_type="latency" if err_rate < 0.1 else "network",
                            modality="trace",
                            shape="tail_latency" if err_rate < 0.1 else "error_spike",
                            onset_time=format_timestamp(onset_ts, tz=UTC8),
                            onset_epoch=onset_ts,
                            severity_score=round(err_rate * 20.0 + p95 / 100.0, 3),
                            supporting_kpis=["trace_p95_ms", "trace_error_rate"],
                            coarse_reasons=_coarse_reasons_for_resource(
                                "network", case.candidate_reasons
                            ),
                            summary=f"Callee trace p95={p95:.1f}ms, error_rate={err_rate:.2%} over {len(grp)} spans.",
                            is_strict=True,
                        )
                    )

        # 4. Topology pod -> service rollup (EviRCA Sec III-B)
        topo = adapter.load_topology(case)
        pod_to_service: dict[str, str] = topo.get("hierarchy", {}).get("pod_to_service", {})
        if pod_to_service and strict_cards:
            svc_buckets: dict[tuple[str, str], list[EvidenceCard]] = {}
            for card in strict_cards:
                svc = pod_to_service.get(card.component)
                if svc:
                    svc_buckets.setdefault((svc, card.resource_type), []).append(card)
            for (svc, rtype), children in svc_buckets.items():
                if len(children) >= 2:
                    earliest = min(children, key=lambda c: c.onset_epoch)
                    strict_cards.append(
                        EvidenceCard(
                            component=svc,
                            resource_type=rtype,
                            modality="rollup",
                            shape="majority_pod_rollup",
                            onset_time=earliest.onset_time,
                            onset_epoch=earliest.onset_epoch,
                            severity_score=round(
                                max(c.severity_score for c in children) * 1.05, 3
                            ),
                            supporting_kpis=sorted(
                                {k for c in children for k in c.supporting_kpis}
                            ),
                            coarse_reasons=earliest.coarse_reasons,
                            summary=f"Rolled up from {len(children)} anomalous pods under service {svc}.",
                            is_strict=True,
                        )
                    )

        # Rank primarily by earliest onset time & high severity
        strict_cards.sort(key=lambda c: (-c.severity_score, c.onset_epoch))
        weak_leads.sort(key=lambda c: (-c.severity_score, c.onset_epoch))

        # Guarantee non-empty fallback
        if not strict_cards and not weak_leads and case.candidate_components:
            weak_leads.append(
                EvidenceCard(
                    component=case.candidate_components[0],
                    resource_type="application",
                    modality="fallback",
                    shape="none",
                    onset_time=format_timestamp(case.window_start, tz=UTC8),
                    onset_epoch=case.window_start,
                    severity_score=0.0,
                    coarse_reasons=case.candidate_reasons[:1],
                    summary="No statistical anomaly breached thresholds; safety-net fallback candidate.",
                    is_strict=False,
                )
            )

        return {"entries": strict_cards, "weak_leads": weak_leads}


_EVIRCA_L2_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_entries",
            "description": "List all strict multimodal evidence cards (and weak_leads fallback if needed).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_component",
            "description": "Inspect all evidence cards and topology neighbors for a specific candidate component.",
            "parameters": {
                "type": "object",
                "properties": {"component": {"type": "string"}},
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final structured root-cause diagnosis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "root_causes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "occurrence_datetime": {"type": "string"},
                                "component": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["component"],
                        },
                    },
                    "ranked_components": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "reasoning": {"type": "string"},
                },
                "required": ["root_causes"],
            },
        },
    },
]

_EVIRCA_L2_SYSTEM = (
    "You are the EviRCA L2 Evidence Reasoner. You never read raw telemetry; instead you "
    "reason strictly over pre-extracted deterministic Evidence Cards using read-only tools "
    "(list_entries, get_component, submit_answer). Remember: the loudest caller is often a "
    "victim; prefer earlier onset timestamps, upstream-to-downstream propagation order, and "
    "specific resource-exhaustion signatures over generic latency symptoms."
)


class EviRCABaseline:
    """Baseline 2: EviRCA deterministic 4-shape evidence cards + L2 tool reasoner."""

    agent_name = "baseline_evirca"

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        *,
        extractor: Optional[DeterministicEvidenceExtractor] = None,
        max_steps: int = 8,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.llm = llm_client
        self.extractor = extractor or DeterministicEvidenceExtractor()
        self.max_steps = int(max_steps)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    def _deterministic_fallback_decision(
        self, cards: list[EvidenceCard], case: RCACase
    ) -> DecisionOutput:
        # Rank unique components prioritizing earliest onset among high-severity cards
        ranked_cards = sorted(cards, key=lambda c: (c.onset_epoch, -c.severity_score))
        ranked_comps: list[str] = []
        selected_items: list[RootCauseItem] = []
        for c in ranked_cards:
            if c.component not in ranked_comps:
                ranked_comps.append(c.component)
                if len(selected_items) < case.num_faults:
                    selected_items.append(
                        RootCauseItem(
                            component=c.component,
                            reason=c.coarse_reasons[0] if c.coarse_reasons else "",
                            occurrence_datetime=c.onset_time,
                        )
                    )

        formatted = format_openrca_prediction(
            selected_items,
            expected_num_faults=case.num_faults,
            asked_fields=case.asked_fields,
            default_datetime=format_timestamp(case.window_start, tz=UTC8),
            default_component=ranked_comps[0] if ranked_comps else "",
            default_reason=case.candidate_reasons[0] if case.candidate_reasons else "",
        )
        return DecisionOutput(
            raw_text=formatted,
            formatted_prediction=formatted,
            predicted_root_causes=selected_items,
            ranked_components=ranked_comps[:5],
            reasoning="Deterministic EviRCA top-N evidence-card ranking (no LLM).",
        )

    def run_case(
        self,
        adapter: BaseBenchmarkAdapter,
        case: RCACase,
        *,
        seed: int = 0,
    ) -> AgentTrajectory:
        t0 = time.perf_counter()
        pkg = self.extractor.extract(adapter, case)
        strict_cards = pkg["entries"]
        weak_leads = pkg["weak_leads"]
        pool = strict_cards if strict_cards else weak_leads
        topo = adapter.load_topology(case)

        evidence_steps: list[ToolCallRecord] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        if self.llm is None:
            # Deterministic ablation lower bound (matches EviRCA --tag det)
            evidence_steps.append(
                ToolCallRecord(
                    step=1,
                    tool_name="list_entries",
                    arguments={},
                    output=json.dumps([c.to_dict() for c in pool[:15]], ensure_ascii=False),
                    queried_components=sorted({c.component for c in pool}),
                    success=True,
                )
            )
            decision = self._deterministic_fallback_decision(pool, case)
            return AgentTrajectory(
                case_id=case.case_id,
                benchmark=case.benchmark,
                system=case.system,
                agent_name=f"{self.agent_name}_det",
                model_name="deterministic",
                seed=seed,
                evidence_steps=evidence_steps,
                decision_output=decision,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                metadata={
                    "strict_card_count": len(strict_cards),
                    "weak_lead_count": len(weak_leads),
                },
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _EVIRCA_L2_SYSTEM},
            {"role": "user", "content": build_user_prompt(case)},
        ]

        submitted_decision: Optional[DecisionOutput] = None
        step_idx = 0

        for _ in range(self.max_steps):
            resp = self.llm.chat(
                messages,
                tools=_EVIRCA_L2_TOOLS,
                temperature=self.temperature,
                seed=seed,
                max_tokens=self.max_tokens,
            )
            for k in usage_totals:
                usage_totals[k] += int(resp.usage.get(k, 0))

            calls = resp.tool_calls or parse_text_tool_calls(resp.content)
            if not calls:
                submitted_decision = parse_decision_output(resp.content, case)
                messages.append({"role": "assistant", "content": resp.content})
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments, ensure_ascii=False),
                            },
                        }
                        for c in calls
                    ],
                }
            )

            for c in calls:
                step_idx += 1
                if c.name == "list_entries":
                    payload = {
                        "strict_entries": [x.to_dict() for x in strict_cards[:15]],
                        "weak_leads": [x.to_dict() for x in weak_leads[:10]]
                        if not strict_cards
                        else [],
                    }
                    out_txt = json.dumps(payload, ensure_ascii=False, indent=2)
                    evidence_steps.append(
                        ToolCallRecord(
                            step=step_idx,
                            tool_name="list_entries",
                            arguments={},
                            output=out_txt,
                            queried_components=[],
                        )
                    )
                elif c.name == "get_component":
                    comp = str(c.arguments.get("component", "")).strip()
                    matched = [
                        x.to_dict()
                        for x in (strict_cards + weak_leads)
                        if x.component.lower() == comp.lower()
                    ]
                    edges = [
                        e
                        for e in topo.get("edges", [])
                        if str(e.get("source", "")).lower() == comp.lower()
                        or str(e.get("target", "")).lower() == comp.lower()
                    ]
                    out_txt = json.dumps(
                        {"component": comp, "cards": matched, "topology_edges": edges},
                        ensure_ascii=False,
                        indent=2,
                    )
                    evidence_steps.append(
                        ToolCallRecord(
                            step=step_idx,
                            tool_name="get_component",
                            arguments={"component": comp},
                            output=out_txt,
                            queried_components=[comp] if comp else [],
                        )
                    )
                elif c.name == "submit_answer":
                    raw_submit = json.dumps(c.arguments, ensure_ascii=False)
                    submitted_decision = parse_decision_output(raw_submit, case)
                    out_txt = json.dumps({"status": "accepted"})
                else:
                    out_txt = json.dumps({"status": "error", "error": f"Unknown tool {c.name}"})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": c.id,
                        "name": c.name,
                        "content": out_txt,
                    }
                )

            if submitted_decision is not None:
                break

        if submitted_decision is None:
            submitted_decision = self._deterministic_fallback_decision(pool, case)

        return AgentTrajectory(
            case_id=case.case_id,
            benchmark=case.benchmark,
            system=case.system,
            agent_name=self.agent_name,
            model_name=getattr(self.llm, "model", "unknown"),
            seed=seed,
            evidence_steps=evidence_steps,
            decision_output=submitted_decision,
            messages=messages,
            usage=usage_totals,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            metadata={
                "strict_card_count": len(strict_cards),
                "weak_lead_count": len(weak_leads),
            },
        )
