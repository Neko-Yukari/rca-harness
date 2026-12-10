"""Unit and live-process integration tests for PiRCAAgent."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from rca_eval.agents.pi_agent import (
    PiRCAAgent,
    _LocalToolboxBridge,
    parse_pi_json_events,
    resolve_pi_command,
)
from rca_eval.agents.react_agent import SYSTEM_PROMPT
from rca_eval.evaluators.openrca_scorer import evaluate_openrca_single
from rca_eval.tools import RCAToolbox


def _pi_is_available() -> bool:
    try:
        resolve_pi_command()
        return True
    except FileNotFoundError:
        return False


class _MockOpenAISSE:
    """Thread-safe local OpenAI Chat Completions streaming SSE server for live Pi tests."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._idx = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "_MockOpenAISSE":
        mock = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if self.path.rstrip("/") != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                req_json = json.loads(raw)
                with mock._lock:
                    mock.requests.append(req_json)
                    step = mock.script[mock._idx] if mock._idx < len(mock.script) else mock.script[-1]
                    mock._idx += 1

                chunks: list[str] = []
                if "tool_call" in step:
                    tc = step["tool_call"]
                    c1 = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    chunks.append(f"data: {json.dumps(c1)}\n\n")
                    if step.get("reasoning_content"):
                        cr = {
                            "id": f"chatcmpl-{len(mock.requests)}",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": req_json.get("model", "student"),
                            "choices": [{"index": 0, "delta": {"reasoning_content": str(step["reasoning_content"])}, "finish_reason": None}],
                        }
                        chunks.append(f"data: {json.dumps(cr)}\n\n")
                    c2 = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["name"],
                                                "arguments": json.dumps(tc.get("arguments", {})),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                    c3 = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 110, "completion_tokens": 18, "total_tokens": 128},
                    }
                    chunks.extend(
                        [
                            f"data: {json.dumps(c2)}\n\n",
                            f"data: {json.dumps(c3)}\n\n",
                            "data: [DONE]\n\n",
                        ]
                    )
                else:
                    text = str(step.get("content", "{}"))
                    c1 = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    chunks.append(f"data: {json.dumps(c1)}\n\n")
                    if step.get("reasoning_content"):
                        cr = {
                            "id": f"chatcmpl-{len(mock.requests)}",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": req_json.get("model", "student"),
                            "choices": [{"index": 0, "delta": {"reasoning_content": str(step["reasoning_content"])}, "finish_reason": None}],
                        }
                        chunks.append(f"data: {json.dumps(cr)}\n\n")
                    ct = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                    }
                    c2 = {
                        "id": f"chatcmpl-{len(mock.requests)}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": req_json.get("model", "student"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 140, "completion_tokens": 35, "total_tokens": 175},
                    }
                    chunks.extend(
                        [
                            f"data: {json.dumps(ct)}\n\n",
                            f"data: {json.dumps(c2)}\n\n",
                            "data: [DONE]\n\n",
                        ]
                    )

                body = "".join(chunks).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def test_resolve_pi_command_with_explicit_paths(tmp_path: Path) -> None:
    cli_js = tmp_path / "cli.js"
    node_exe = tmp_path / ("node.exe" if (tmp_path.anchor or True) else "node")
    cli_js.write_text("// stub", encoding="utf-8")
    node_exe.write_text("stub", encoding="utf-8")
    cmd = resolve_pi_command(pi_cli_js=cli_js, node_exe=node_exe)
    assert cmd == [str(node_exe), str(cli_js)]


def test_local_toolbox_bridge_executes_and_records(synthetic_incident_adapter) -> None:
    adapter, case = synthetic_incident_adapter
    toolbox = RCAToolbox(adapter, case)

    with _LocalToolboxBridge(toolbox) as bridge:
        with urllib.request.urlopen(f"{bridge.url}/health", timeout=2) as resp:
            assert resp.status == 200

        req1 = urllib.request.Request(
            f"{bridge.url}/tool",
            data=json.dumps({"name": "list_services", "arguments": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=2) as resp1:
            data1 = json.loads(resp1.read().decode("utf-8"))
        assert data1["success"] is True
        assert "inventory-db" in data1["output"]

        req2 = urllib.request.Request(
            f"{bridge.url}/tool",
            data=json.dumps({"name": "query_metrics", "arguments": {"component": "inventory-db"}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=2) as resp2:
            data2 = json.loads(resp2.read().decode("utf-8"))
        assert data2["success"] is True
        assert len(bridge.records) == 2
        assert bridge.records[1].queried_components == ["inventory-db"]


def test_parse_pi_json_events_extracts_text_usage_and_errors() -> None:
    sample_jsonl = "\n".join(
        [
            "not valid json noise",
            json.dumps({"type": "agent_start"}),
            json.dumps(
                {
                    "type": "turn_end",
                    "turnIndex": 0,
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "id": "tc1", "name": "list_services", "arguments": {}}],
                        "usage": {"input": 100, "output": 15, "totalTokens": 115},
                        "stopReason": "toolUse",
                    },
                    "toolResults": [{"toolCallId": "tc1"}],
                }
            ),
            json.dumps(
                {
                    "type": "tool_execution_end",
                    "toolCallId": "tc_bad",
                    "toolName": "query_metrics",
                    "isError": True,
                    "result": {"content": [{"type": "text", "text": "- component: missing"}]},
                }
            ),
            json.dumps(
                {
                    "type": "turn_end",
                    "turnIndex": 1,
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": "<think>internal thought</think>\n{\"root_causes\":[{\"component\":\"inventory-db\"}]}",
                            }
                        ],
                        "usage": {"input": 200, "output": 25, "totalTokens": 225},
                        "stopReason": "stop",
                    },
                    "toolResults": [],
                }
            ),
        ]
    )
    parsed = parse_pi_json_events(sample_jsonl)
    assert parsed["pi_turns"] == 2
    assert parsed["parse_errors"] == 1
    assert parsed["tool_execution_count"] == 1
    assert len(parsed["tool_errors"]) == 1
    assert parsed["usage"] == {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}
    assert parsed["stop_reason"] == "stop"
    assert "<think>" not in parsed["final_raw_text"]
    assert "inventory-db" in parsed["final_raw_text"]


@pytest.mark.skipif(not _pi_is_available(), reason="pi CLI is not installed on this machine")
def test_pi_agent_end_to_end_live_mock_sse(synthetic_incident_adapter) -> None:
    adapter, case = synthetic_incident_adapter
    final_decision = json.dumps(
        {
            "root_causes": [
                {
                    "occurrence_datetime": "2025-05-01 14:05:00",
                    "component": "inventory-db",
                    "reason": "High Disk Space Usage",
                }
            ],
            "ranked_components": ["inventory-db", "payment-service"],
            "reasoning": "Disk pressure Z-score spike observed on inventory-db.",
        }
    )
    script = [
        {"tool_call": {"id": "call_1", "name": "list_services", "arguments": {}}},
        {
            "tool_call": {
                "id": "call_2",
                "name": "query_metrics",
                "arguments": {"component": "inventory-db"},
            }
        },
        {"content": final_decision},
    ]

    with _MockOpenAISSE(script) as mock_llm:
        agent = PiRCAAgent(
            base_url=mock_llm.base_url,
            api_key="EMPTY",
            model_name="student",
            max_steps=12,
            temperature=0.6,
            max_tokens=1024,
            enable_thinking=False,
            timeout_seconds=60.0,
        )
        traj = agent.run_case(adapter, case, seed=7)

    assert len(mock_llm.requests) == 3
    first_req = mock_llm.requests[0]
    declared_tools = {t["function"]["name"] for t in first_req.get("tools", [])}
    assert declared_tools == {
        "list_services",
        "query_metrics",
        "query_logs",
        "query_traces",
        "get_topology",
    }
    assert first_req["temperature"] == 0.6
    assert first_req["seed"] == 7
    assert first_req["max_tokens"] == 1024
    assert first_req["chat_template_kwargs"]["enable_thinking"] is False
    assert first_req["messages"][0]["role"] == "system"
    assert SYSTEM_PROMPT in first_req["messages"][0]["content"]

    assert traj.agent_name == "pi_harness"
    assert len(traj.evidence_steps) == 2
    assert traj.evidence_steps[0].tool_name == "list_services"
    assert traj.evidence_steps[1].tool_name == "query_metrics"
    assert traj.evidence_steps[1].queried_components == ["inventory-db"]
    assert traj.usage["total_tokens"] > 0

    ev = evaluate_openrca_single(traj.decision_output.formatted_prediction, case.scoring_points)
    assert ev.strict_correct is True
    assert ev.component_top1 is True


@pytest.mark.skipif(not _pi_is_available(), reason="pi CLI is not installed on this machine")
def test_pi_agent_max_steps_budget_forces_final_decision(synthetic_incident_adapter) -> None:
    adapter, case = synthetic_incident_adapter
    final_decision = json.dumps(
        {
            "root_causes": [
                {
                    "occurrence_datetime": "2025-05-01 14:05:00",
                    "component": "inventory-db",
                    "reason": "High Disk Space Usage",
                }
            ],
            "ranked_components": ["inventory-db"],
            "reasoning": "Stopped after budget limit.",
        }
    )
    script = [
        {"tool_call": {"id": "call_1", "name": "list_services", "arguments": {}}},
        {"content": final_decision},
    ]

    with _MockOpenAISSE(script) as mock_llm:
        agent = PiRCAAgent(
            base_url=mock_llm.base_url,
            model_name="student",
            max_steps=1,
            timeout_seconds=60.0,
        )
        traj = agent.run_case(adapter, case, seed=0)

    assert len(mock_llm.requests) == 2
    second_req = mock_llm.requests[1]
    assert not second_req.get("tools")
    assert "Investigation budget reached" in json.dumps(second_req["messages"])
    assert len(traj.evidence_steps) == 1
    assert traj.decision_output.predicted_root_causes[0].component == "inventory-db"


@pytest.mark.skipif(not _pi_is_available(), reason="pi CLI is not installed on this machine")
def test_pi_live_enable_thinking_parity(synthetic_incident_adapter) -> None:
    adapter, case = synthetic_incident_adapter
    final_decision = json.dumps(
        {
            "root_causes": [
                {
                    "occurrence_datetime": "2025-05-01 14:05:00",
                    "component": "inventory-db",
                    "reason": "High Disk Space Usage",
                }
            ],
            "ranked_components": ["inventory-db", "payment-service"],
            "reasoning": "Disk pressure verified.",
        }
    )
    script = [
        {
            "reasoning_content": "First check available services via list_services.",
            "tool_call": {"id": "call_1", "name": "list_services", "arguments": {}},
        },
        {
            "reasoning_content": "Service list confirmed inventory-db; emit final answer.",
            "content": final_decision,
        },
    ]

    with _MockOpenAISSE(script) as mock_llm:
        agent = PiRCAAgent(
            base_url=mock_llm.base_url,
            api_key="EMPTY",
            model_name="student",
            max_steps=6,
            temperature=0.6,
            max_tokens=2048,
            enable_thinking=True,
            timeout_seconds=60.0,
        )
        traj = agent.run_case(adapter, case, seed=3)

    assert len(mock_llm.requests) == 2
    for req in mock_llm.requests:
        assert req["chat_template_kwargs"] == {
            "enable_thinking": True,
            "preserve_thinking": False,
        }
    # Turn 2 must NOT replay historical reasoning_content from Turn 1
    turn2_serialized = json.dumps(mock_llm.requests[1]["messages"], ensure_ascii=False)
    assert "reasoning_content" not in turn2_serialized
    assert "First check available services" not in turn2_serialized

    assert traj.metadata["enable_thinking"] is True
    assert traj.metadata["thinking_chars_total"] > 0
    assert any(m.get("thinking_chars", 0) > 0 for m in traj.messages)
    assert traj.decision_output.predicted_root_causes[0].component == "inventory-db"
    assert traj.decision_output.predicted_root_causes[0].reason == "High Disk Space Usage"
