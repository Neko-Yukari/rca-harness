"""Unified data schemas for cross-benchmark RCA cases and two-layer agent trajectories."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class CausalGraph:
    """Verified directed causal propagation graph (e.g., OpenRCA 2.0 PAVE graph)."""

    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    alarm_nodes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [[u, v] for u, v in self.edges],
            "alarm_nodes": list(self.alarm_nodes),
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> Optional["CausalGraph"]:
        if data is None:
            return None
        edges = [tuple(e) for e in data.get("edges", []) if len(e) == 2]
        return cls(
            nodes=list(data.get("nodes", [])),
            edges=[(str(u), str(v)) for u, v in edges],
            alarm_nodes=list(data.get("alarm_nodes", [])),
        )


@dataclass
class RootCauseItem:
    """Single root-cause tuple across benchmarks.

    OpenRCA uses all three fields (subset controlled by ``asked_fields``);
    RCAEval primarily evaluates ``component``; OpenRCA 2.0 evaluates ``(component, reason)``.
    """

    component: str
    reason: str = ""
    occurrence_datetime: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "occurrence_datetime": self.occurrence_datetime,
            "component": self.component,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RootCauseItem":
        return cls(
            component=str(
                data.get("component")
                or data.get("root cause component")
                or ""
            ),
            reason=str(
                data.get("reason")
                or data.get("root cause reason")
                or ""
            ),
            occurrence_datetime=str(
                data.get("occurrence_datetime")
                or data.get("root cause occurrence datetime")
                or ""
            ),
        )


@dataclass
class RCACase:
    """Benchmark-agnostic incident representation shared across OpenRCA, RCAEval, and OpenRCA 2.0."""

    case_id: str
    benchmark: str  # "openrca" | "rcaeval" | "openrca2"
    system: str
    window_start: float  # Unix epoch seconds
    window_end: float  # Unix epoch seconds
    query_text: str
    num_faults: int = 1
    asked_fields: list[str] = field(default_factory=lambda: ["component"])
    candidate_components: list[str] = field(default_factory=list)
    candidate_reasons: list[str] = field(default_factory=list)
    ground_truth: list[RootCauseItem] = field(default_factory=list)
    causal_graph: Optional[CausalGraph] = None
    scoring_points: Optional[str] = None
    task_index: Optional[str] = None
    available_modalities: list[str] = field(
        default_factory=lambda: ["metrics", "logs", "traces"]
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ground_truth_components(self) -> list[str]:
        return [item.component for item in self.ground_truth if item.component]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "benchmark": self.benchmark,
            "system": self.system,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "query_text": self.query_text,
            "num_faults": self.num_faults,
            "asked_fields": list(self.asked_fields),
            "candidate_components": list(self.candidate_components),
            "candidate_reasons": list(self.candidate_reasons),
            "ground_truth": [g.to_dict() for g in self.ground_truth],
            "causal_graph": self.causal_graph.to_dict() if self.causal_graph else None,
            "scoring_points": self.scoring_points,
            "task_index": self.task_index,
            "available_modalities": list(self.available_modalities),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RCACase":
        return cls(
            case_id=str(data["case_id"]),
            benchmark=str(data["benchmark"]),
            system=str(data["system"]),
            window_start=float(data["window_start"]),
            window_end=float(data["window_end"]),
            query_text=str(data["query_text"]),
            num_faults=int(data.get("num_faults", 1)),
            asked_fields=list(data.get("asked_fields", ["component"])),
            candidate_components=list(data.get("candidate_components", [])),
            candidate_reasons=list(data.get("candidate_reasons", [])),
            ground_truth=[
                RootCauseItem.from_dict(item) for item in data.get("ground_truth", [])
            ],
            causal_graph=CausalGraph.from_dict(data.get("causal_graph")),
            scoring_points=data.get("scoring_points"),
            task_index=data.get("task_index"),
            available_modalities=list(
                data.get("available_modalities", ["metrics", "logs", "traces"])
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class ToolCallRecord:
    """Single step in the Evidence Gathering Layer (Steps 1..N)."""

    step: int
    tool_name: str
    arguments: dict[str, Any]
    output: str
    queried_components: list[str] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCallRecord":
        return cls(
            step=int(data["step"]),
            tool_name=str(data["tool_name"]),
            arguments=dict(data.get("arguments", {})),
            output=str(data.get("output", "")),
            queried_components=list(data.get("queried_components", [])),
            success=bool(data.get("success", True)),
            error=data.get("error"),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


@dataclass
class DecisionOutput:
    """Final Decision Layer output produced after evidence gathering."""

    raw_text: str
    formatted_prediction: str
    predicted_root_causes: list[RootCauseItem] = field(default_factory=list)
    ranked_components: list[str] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "formatted_prediction": self.formatted_prediction,
            "predicted_root_causes": [r.to_dict() for r in self.predicted_root_causes],
            "ranked_components": list(self.ranked_components),
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionOutput":
        return cls(
            raw_text=str(data.get("raw_text", "")),
            formatted_prediction=str(data.get("formatted_prediction", "")),
            predicted_root_causes=[
                RootCauseItem.from_dict(r)
                for r in data.get("predicted_root_causes", [])
            ],
            ranked_components=list(data.get("ranked_components", [])),
            reasoning=str(data.get("reasoning", "")),
        )


@dataclass
class AgentTrajectory:
    """Full RCA trajectory explicitly split into evidence_steps and decision_output.

    This two-layer separation directly supports:
    - Week 10 independent evidence-layer metrics (RCHR, FHS, CPR), and
    - Week 11 2x2 evidence-layer x decision-layer cross-swap re-judgment.
    """

    case_id: str
    benchmark: str
    system: str
    agent_name: str
    model_name: str
    seed: int = 0
    evidence_steps: list[ToolCallRecord] = field(default_factory=list)
    decision_output: DecisionOutput = field(
        default_factory=lambda: DecisionOutput(raw_text="", formatted_prediction="")
    )
    messages: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def render_evidence_transcript(self) -> str:
        """Render the verbatim evidence-gathering steps for cross-swap re-judgment."""
        if not self.evidence_steps:
            return "(No tool calls were executed during evidence gathering.)"
        blocks: list[str] = []
        for rec in self.evidence_steps:
            args_str = json.dumps(rec.arguments, ensure_ascii=False, sort_keys=True)
            blocks.append(
                f"[Step {rec.step}] Tool: {rec.tool_name}({args_str})\n"
                f"Output:\n{rec.output}"
            )
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "benchmark": self.benchmark,
            "system": self.system,
            "agent_name": self.agent_name,
            "model_name": self.model_name,
            "seed": self.seed,
            "evidence_steps": [s.to_dict() for s in self.evidence_steps],
            "decision_output": self.decision_output.to_dict(),
            "messages": list(self.messages),
            "usage": dict(self.usage),
            "elapsed_seconds": self.elapsed_seconds,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentTrajectory":
        return cls(
            case_id=str(data["case_id"]),
            benchmark=str(data["benchmark"]),
            system=str(data["system"]),
            agent_name=str(data.get("agent_name", "unknown")),
            model_name=str(data.get("model_name", "unknown")),
            seed=int(data.get("seed", 0)),
            evidence_steps=[
                ToolCallRecord.from_dict(s) for s in data.get("evidence_steps", [])
            ],
            decision_output=DecisionOutput.from_dict(data.get("decision_output", {})),
            messages=list(data.get("messages", [])),
            usage={str(k): int(v) for k, v in data.get("usage", {}).items()},
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )


def save_trajectories_jsonl(
    trajectories: Iterable[AgentTrajectory], path: str | Path
) -> Path:
    """Write trajectories to a UTF-8 JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_trajectories_jsonl(path: str | Path) -> list[AgentTrajectory]:
    """Load trajectories from a UTF-8 JSONL file."""
    in_path = Path(path)
    trajectories: list[AgentTrajectory] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            trajectories.append(AgentTrajectory.from_dict(json.loads(line)))
    return trajectories
