"""Unified ReAct RCA Agent running identically across OpenRCA, RCAEval, and OpenRCA 2.0.

Zero benchmark-specific branches in the reasoning/tool loop:
- Interacts exclusively through the 5 standard read-only tools in ``RCAToolbox``;
- Produces an ``AgentTrajectory`` cleanly split into ``evidence_steps`` (Steps 1..N)
  and ``decision_output`` (Final step).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from rca_eval.adapters.base import BaseBenchmarkAdapter
from rca_eval.agents.llm_client import (
    LLMClient,
    LLMToolCall,
    strip_thinking_tags,
    trim_messages_to_char_budget,
)
from rca_eval.evaluators.openrca_scorer import (
    _extract_json_objects_loose,
    extract_top_json_blobs,
    format_openrca_prediction,
)
from rca_eval.schema import AgentTrajectory, DecisionOutput, RCACase, RootCauseItem, ToolCallRecord
from rca_eval.timeutil import UTC8, format_timestamp
from rca_eval.tools import RCAToolbox

SYSTEM_PROMPT = (
    "You are a microservice Root Cause Analysis (RCA) investigator.\n"
    "Investigate incidents strictly by calling the 5 read-only telemetry tools: "
    "list_services, query_metrics, query_logs, query_traces, and get_topology.\n"
    "Investigation principles:\n"
    "1. Call list_services first to inspect available components and modalities.\n"
    "2. Distinguish downstream/caller symptom victims from the earliest root-cause source "
    "by comparing anomaly onset times and call topology.\n"
    "3. If a modality is unavailable (e.g., no logs), switch immediately to the available modalities.\n"
    "4. Once you have sufficient telemetry evidence, stop calling tools and emit your final answer "
    "strictly as a valid JSON object matching the requested output contract."
)

_TEXT_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE
)


def build_user_prompt(case: RCACase) -> str:
    """Build a benchmark-uniform user prompt from an RCACase."""
    lines = [
        f"Incident Query: {case.query_text}",
        f"Time Window (UTC+8): {format_timestamp(case.window_start, tz=UTC8)} "
        f"to {format_timestamp(case.window_end, tz=UTC8)}",
        f"Expected Root Cause Count: {case.num_faults}",
        f"Required Output Fields: {', '.join(case.asked_fields)}",
        f"Available Telemetry Modalities: {', '.join(case.available_modalities)}",
    ]
    if case.candidate_components:
        comp_preview = ", ".join(case.candidate_components[:80])
        lines.append(f"Candidate Components ({len(case.candidate_components)}): {comp_preview}")
    if case.candidate_reasons and "reason" in case.asked_fields:
        lines.append(f"Candidate Reasons: {', '.join(case.candidate_reasons)}")

    lines.append(
        "\nWhen finished investigating, return ONLY a JSON object with this structure:\n"
        '{\n'
        '  "root_causes": [\n'
        '    {"occurrence_datetime": "YYYY-MM-DD HH:MM:SS", '
        '"component": "<exact candidate component>", '
        '"reason": "<exact candidate reason>"}\n'
        '  ],\n'
        '  "ranked_components": ["<rank-1 component>", "<rank-2>", "<rank-3>", "<rank-4>", "<rank-5>"],\n'
        '  "reasoning": "<concise evidence-backed summary>"\n'
        '}'
    )
    return "\n".join(lines)


def parse_text_tool_calls(content: str) -> list[LLMToolCall]:
    """Fallback parser for models emitting ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``."""
    calls: list[LLMToolCall] = []
    for idx, raw in enumerate(_TEXT_TOOL_CALL_RE.findall(content or "")):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(
                LLMToolCall(
                    id=f"text_call_{idx}",
                    name=str(obj["name"]),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
    return calls


def parse_decision_output(raw_text: str, case: RCACase) -> DecisionOutput:
    """Parse raw model conclusion into a unified DecisionOutput with locked-key formatting."""
    clean = strip_thinking_tags(raw_text)
    top_blobs = extract_top_json_blobs(clean)
    objs = _extract_json_objects_loose(clean)

    items: list[RootCauseItem] = []
    ranked: list[str] = []
    reasoning = ""

    # Pick the last balanced top-level dict that carries unified wrapper keys
    wrapper_dicts = [
        b
        for b in top_blobs
        if isinstance(b, dict)
        and any(k in b for k in ("root_causes", "ranked_components", "reasoning"))
    ]
    top_blob = wrapper_dicts[-1] if wrapper_dicts else (
        top_blobs[-1] if (top_blobs and isinstance(top_blobs[-1], dict)) else None
    )

    if isinstance(top_blob, dict):
        if isinstance(top_blob.get("ranked_components"), list):
            ranked = [str(c).strip() for c in top_blob["ranked_components"] if str(c).strip()]
        if top_blob.get("reasoning"):
            reasoning = str(top_blob["reasoning"]).strip()
        if isinstance(top_blob.get("root_causes"), list):
            for entry in top_blob["root_causes"]:
                if isinstance(entry, dict):
                    items.append(
                        RootCauseItem(
                            component=str(
                                entry.get("component")
                                or entry.get("root cause component")
                                or entry.get("service")
                                or ""
                            ).strip(),
                            reason=str(
                                entry.get("reason")
                                or entry.get("root cause reason")
                                or entry.get("fault_kind")
                                or ""
                            ).strip(),
                            occurrence_datetime=str(
                                entry.get("occurrence_datetime")
                                or entry.get("root cause occurrence datetime")
                                or entry.get("datetime")
                                or ""
                            ).strip(),
                        )
                    )

    if not items and objs:
        for obj in objs:
            comp = (
                obj.get("root cause component")
                or obj.get("component")
                or obj.get("service")
                or ""
            )
            reason = (
                obj.get("root cause reason")
                or obj.get("reason")
                or obj.get("fault_kind")
                or ""
            )
            dt = (
                obj.get("root cause occurrence datetime")
                or obj.get("occurrence_datetime")
                or obj.get("datetime")
                or ""
            )
            if comp or reason or dt:
                items.append(
                    RootCauseItem(
                        component=str(comp).strip(),
                        reason=str(reason).strip(),
                        occurrence_datetime=str(dt).strip(),
                    )
                )

    # Synchronize ranked_components and predicted_root_causes
    for item in items:
        if item.component and item.component not in ranked:
            ranked.append(item.component)
    if not items and ranked:
        items = [RootCauseItem(component=ranked[0])]

    default_dt = format_timestamp(case.window_start, tz=UTC8)
    default_comp = ranked[0] if ranked else (
        case.candidate_components[0] if case.candidate_components else ""
    )
    default_reason = case.candidate_reasons[0] if case.candidate_reasons else ""

    formatted = format_openrca_prediction(
        items,
        expected_num_faults=case.num_faults,
        asked_fields=case.asked_fields,
        default_datetime=default_dt,
        default_component=default_comp,
        default_reason=default_reason,
    )

    return DecisionOutput(
        raw_text=raw_text,
        formatted_prediction=formatted,
        predicted_root_causes=items,
        ranked_components=ranked[:5],
        reasoning=reasoning,
    )


class UnifiedReActAgent:
    """Single-codebase ReAct agent operating unchanged across OpenRCA, RCAEval, and OpenRCA 2.0."""

    agent_name = "unified_react"

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_steps: int = 15,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        max_context_chars: int = 22000,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm_client
        self.max_steps = int(max_steps)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_context_chars = int(max_context_chars)
        self.system_prompt = system_prompt

    def run_case(
        self,
        adapter: BaseBenchmarkAdapter,
        case: RCACase,
        *,
        seed: int = 0,
    ) -> AgentTrajectory:
        """Execute a complete investigation on any benchmark case without code modification."""
        t0 = time.perf_counter()

        toolbox = RCAToolbox(adapter, case)
        model_case = toolbox.get_model_facing_case()
        user_prompt = build_user_prompt(model_case)
        sys_prompt = self.system_prompt

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        evidence_steps: list[ToolCallRecord] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        thinking_chars_total = 0
        final_raw_text = ""

        for _ in range(self.max_steps):
            req_messages = trim_messages_to_char_budget(
                messages, max_context_chars=self.max_context_chars
            )
            resp = self.llm.chat(
                req_messages,
                tools=toolbox.tool_schemas,
                temperature=self.temperature,
                seed=seed,
                max_tokens=self.max_tokens,
            )
            for k in usage_totals:
                usage_totals[k] += int(resp.usage.get(k, 0))
            thinking_chars_total += len(getattr(resp, "reasoning_content", "") or "")

            tool_calls = resp.tool_calls or parse_text_tool_calls(resp.content)
            if not tool_calls:
                final_raw_text = resp.content
                messages.append({"role": "assistant", "content": resp.content})
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                rec = toolbox.execute(tc.name, tc.arguments)
                evidence_steps.append(rec)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": rec.output,
                    }
                )
        else:
            # Step budget exhausted -> force one final decision turn without tools
            force_msg = (
                "Investigation budget reached. Do not call more tools. "
                "Output your final JSON root-cause decision now based strictly on the gathered evidence."
            )
            messages.append({"role": "user", "content": force_msg})
            req_messages = trim_messages_to_char_budget(
                messages, max_context_chars=self.max_context_chars
            )
            resp = self.llm.chat(
                req_messages,
                tools=None,
                temperature=self.temperature,
                seed=seed,
                max_tokens=self.max_tokens,
            )
            for k in usage_totals:
                usage_totals[k] += int(resp.usage.get(k, 0))
            thinking_chars_total += len(getattr(resp, "reasoning_content", "") or "")
            final_raw_text = resp.content
            messages.append({"role": "assistant", "content": resp.content})

        decision = parse_decision_output(final_raw_text, model_case)

        return AgentTrajectory(
            case_id=case.case_id,
            benchmark=case.benchmark,
            system=case.system,
            agent_name=self.agent_name,
            model_name=getattr(self.llm, "model", "unknown"),
            seed=seed,
            evidence_steps=evidence_steps,
            decision_output=decision,
            messages=messages,
            usage=usage_totals,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            metadata={
                "enable_thinking": getattr(self.llm, "enable_thinking", None),
                "thinking_chars_total": thinking_chars_total,
            },
        )
