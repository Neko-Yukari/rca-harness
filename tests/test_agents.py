"""Tests for UnifiedReActAgent and baseline wrappers over the unified 5-tool harness."""

from __future__ import annotations

from rca_eval.agents import (
    EviRCABaseline,
    LLMResponse,
    LLMToolCall,
    OpenRCAAgentBaseline,
    UnifiedReActAgent,
)
from rca_eval.evaluators import evaluate_openrca_single
from tests.conftest import ScriptedLLMClient


def test_unified_react_agent_multi_turn_tool_loop(synthetic_incident_adapter):
    adapter, case = synthetic_incident_adapter
    mock_llm = ScriptedLLMClient(
        responses=[
            LLMResponse(
                content="Inspecting services first.",
                tool_calls=[LLMToolCall(id="c1", name="list_services", arguments={})],
            ),
            LLMResponse(
                content="Checking disk metrics on inventory-db.",
                tool_calls=[LLMToolCall(id="c2", name="query_metrics", arguments={"component": "inventory-db"})],
            ),
            LLMResponse(
                content='{"root_causes": [{"occurrence_datetime": "2025-05-01 14:05:00", "component": "inventory-db", "reason": "High Disk Space Usage"}], "ranked_components": ["inventory-db", "payment-service"]}',
            ),
        ]
    )
    agent = UnifiedReActAgent(mock_llm, max_steps=6, temperature=0.0)
    traj = agent.run_case(adapter, case, seed=0)
    assert len(traj.evidence_steps) == 2
    assert traj.evidence_steps[0].tool_name == "list_services"
    assert traj.evidence_steps[1].tool_name == "query_metrics"
    score = evaluate_openrca_single(traj.decision_output.formatted_prediction, case.scoring_points)
    assert score.strict_correct is True


def test_evirca_deterministic_and_planner_executor_baselines(synthetic_incident_adapter):
    adapter, case = synthetic_incident_adapter
    ev_agent = EviRCABaseline(llm_client=None)
    ev_traj = ev_agent.run_case(adapter, case)
    assert ev_traj.decision_output.ranked_components[0] == "inventory-db"

    pe_llm = ScriptedLLMClient(
        responses=[
            LLMResponse(content="EXEC: Check metrics on inventory-db."),
            LLMResponse(
                content="",
                tool_calls=[LLMToolCall(id="e1", name="query_metrics", arguments={"component": "inventory-db"})],
            ),
            LLMResponse(content="inventory-db disk_usage jumped to 99.5% at 14:05:00."),
            LLMResponse(
                content='FINAL: {"root_causes": [{"occurrence_datetime": "2025-05-01 14:05:00", "component": "inventory-db", "reason": "High Disk Space Usage"}]}'
            ),
        ]
    )
    pe_agent = OpenRCAAgentBaseline(pe_llm, max_plan_rounds=3, max_exec_steps_per_round=2)
    pe_traj = pe_agent.run_case(adapter, case)
    assert evaluate_openrca_single(pe_traj.decision_output.formatted_prediction, case.scoring_points).strict_correct is True
