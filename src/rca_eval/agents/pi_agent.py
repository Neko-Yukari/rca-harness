"""Pi coding-agent harness integration (`PiRCAAgent`).

Runs our unified 5-tool RCA harness inside ``@earendil-works/pi-coding-agent``
via an isolated extension (``pi_extension/rca_tools.ts``) and a localhost
``RCAToolbox`` HTTP bridge, keeping parity with ``UnifiedReActAgent``:

- Only the 5 read-only RCA tools (``--no-builtin-tools``)
- Isolated temp ``PI_CODING_AGENT_DIR`` and empty ``cwd`` + ``-ne -ns -np -nc --no-mcp --no-themes --no-session --offline``
- Same ``SYSTEM_PROMPT``, ``build_user_prompt``, ``parse_decision_output``,
  decoding settings (``temperature``, ``seed``, ``max_tokens``), and ``max_steps`` budget.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence

from rca_eval.adapters.base import BaseBenchmarkAdapter
from rca_eval.agents.llm_client import strip_thinking_tags
from rca_eval.agents.react_agent import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_decision_output,
)
from rca_eval.schema import AgentTrajectory, RCACase, ToolCallRecord
from rca_eval.tools import RCAToolbox

DEFAULT_EXTENSION_PATH = Path(__file__).resolve().parent / "pi_extension" / "rca_tools.ts"


def resolve_pi_command(
    pi_cli_js: str | Path | None = None,
    node_exe: str | Path | None = None,
) -> list[str]:
    """Resolve ``[node, .../cli.js]`` (or standalone ``pi`` binary) cross-platform."""
    cli_candidates: list[Path] = []
    if pi_cli_js is not None:
        cli_candidates.append(Path(pi_cli_js))
    if env_cli := os.environ.get("PI_CLI_JS"):
        cli_candidates.append(Path(env_cli))

    which_pi = shutil.which("pi") or shutil.which("pi.cmd") or shutil.which("pi.ps1")
    if which_pi:
        pi_path = Path(which_pi).resolve()
        cli_candidates.append(
            pi_path.parent / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
        )
        cli_candidates.append(
            pi_path.parent.parent / "lib" / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
        )

    if appdata := os.environ.get("APPDATA"):
        cli_candidates.append(
            Path(appdata) / "npm" / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
        )
    cli_candidates.extend(
        [
            Path("/usr/local/lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"),
            Path("/usr/lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"),
        ]
    )

    resolved_cli = next((p for p in cli_candidates if p.is_file()), None)

    node_candidates: list[Path] = []
    if node_exe is not None:
        node_candidates.append(Path(node_exe))
    if env_node := os.environ.get("PI_NODE_EXE"):
        node_candidates.append(Path(env_node))
    if which_pi:
        sibling_node = Path(which_pi).resolve().parent / ("node.exe" if os.name == "nt" else "node")
        node_candidates.append(sibling_node)
    if which_node := shutil.which("node"):
        node_candidates.append(Path(which_node))

    resolved_node = next((p for p in node_candidates if p.is_file()), None)

    if resolved_cli is not None and resolved_node is not None:
        return [str(resolved_node), str(resolved_cli)]

    if which_pi and not str(which_pi).lower().endswith((".cmd", ".bat", ".ps1")):
        return [which_pi]

    raise FileNotFoundError(
        "Unable to locate Node.js and @earendil-works/pi-coding-agent CLI entrypoint. "
        "Install `@earendil-works/pi-coding-agent` globally or set PI_CLI_JS / PI_NODE_EXE."
    )


class _LocalToolboxBridge:
    """Thread-safe localhost HTTP bridge executing tool calls via ``RCAToolbox``."""

    def __init__(self, toolbox: RCAToolbox) -> None:
        self.toolbox = toolbox
        self.records: list[ToolCallRecord] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("Toolbox bridge server is not started.")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "_LocalToolboxBridge":
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path.rstrip("/") != "/tool":
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    payload = json.loads(raw)
                    tool_name = str(payload.get("name", ""))
                    arguments = payload.get("arguments")
                    if not isinstance(arguments, dict):
                        arguments = {}
                    with bridge._lock:
                        rec = bridge.toolbox.execute(tool_name, arguments)
                        bridge.records.append(rec)
                    resp = {
                        "output": rec.output,
                        "success": rec.success,
                        "error": rec.error,
                        "step": rec.step,
                        "latency_ms": rec.latency_ms,
                    }
                    body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as exc:  # pragma: no cover - defensive HTTP boundary
                    err = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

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


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _normalize_usage(raw_usage: Any) -> dict[str, int]:
    if not isinstance(raw_usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_tokens = int(raw_usage.get("prompt_tokens") or raw_usage.get("input") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or raw_usage.get("output") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or raw_usage.get("totalTokens") or 0)
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _simplify_pi_message(msg: dict[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role", "unknown"))
    simplified: dict[str, Any] = {"role": role}
    text = _extract_text_from_content(msg.get("content"))
    if text:
        simplified["content"] = text
    elif isinstance(msg.get("content"), str):
        simplified["content"] = msg["content"]
    if isinstance(msg.get("content"), list):
        thinking_blocks = [
            b
            for b in msg["content"]
            if isinstance(b, dict) and b.get("type") == "thinking"
        ]
        if thinking_blocks:
            simplified["thinking_blocks"] = len(thinking_blocks)
            simplified["thinking_chars"] = sum(
                len(str(b.get("thinking") or "")) for b in thinking_blocks
            )
        tool_calls = [
            {"id": b.get("id"), "name": b.get("name"), "arguments": b.get("arguments")}
            for b in msg["content"]
            if isinstance(b, dict) and b.get("type") == "toolCall"
        ]
        if tool_calls:
            simplified["tool_calls"] = tool_calls
    if role == "toolResult":
        simplified["tool_name"] = msg.get("toolName")
        simplified["tool_call_id"] = msg.get("toolCallId")
        simplified["is_error"] = bool(msg.get("isError", False))
    return simplified


def parse_pi_json_events(jsonl_text: str) -> dict[str, Any]:
    """Parse ``pi --mode json`` JSONL stdout into response text, usage, turns, and errors."""
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    pi_turns = 0
    parse_errors = 0
    latest_assistant_text = ""
    last_stop_reason: Optional[str] = None
    last_error_message: Optional[str] = None
    tool_execution_count = 0
    tool_errors: list[dict[str, Any]] = []
    final_messages: list[dict[str, Any]] = []
    seen_assistant_messages = 0

    for line in jsonl_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        if not isinstance(event, dict):
            continue

        etype = event.get("type")
        if etype == "turn_end":
            pi_turns += 1
            msg = event.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                seen_assistant_messages += 1
                txt = strip_thinking_tags(_extract_text_from_content(msg.get("content")))
                if txt:
                    latest_assistant_text = txt
                u = _normalize_usage(msg.get("usage"))
                for k in usage_totals:
                    usage_totals[k] += u[k]
                if msg.get("stopReason") is not None:
                    last_stop_reason = str(msg.get("stopReason"))
                if msg.get("errorMessage"):
                    last_error_message = str(msg.get("errorMessage"))

        elif etype == "message_end":
            msg = event.get("message")
            if isinstance(msg, dict):
                final_messages.append(_simplify_pi_message(msg))
                if msg.get("role") == "assistant" and pi_turns == 0:
                    txt = strip_thinking_tags(_extract_text_from_content(msg.get("content")))
                    if txt:
                        latest_assistant_text = txt

        elif etype == "tool_execution_end":
            tool_execution_count += 1
            if event.get("isError"):
                tool_errors.append(
                    {
                        "toolName": event.get("toolName"),
                        "toolCallId": event.get("toolCallId"),
                        "result": event.get("result"),
                    }
                )

        elif etype == "agent_end":
            msgs = event.get("messages")
            if isinstance(msgs, list) and msgs:
                final_messages = [_simplify_pi_message(m) for m in msgs if isinstance(m, dict)]
                for m in reversed(msgs):
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        txt = strip_thinking_tags(_extract_text_from_content(m.get("content")))
                        if txt and not latest_assistant_text:
                            latest_assistant_text = txt
                        if seen_assistant_messages == 0:
                            u = _normalize_usage(m.get("usage"))
                            for k in usage_totals:
                                usage_totals[k] += u[k]
                        if m.get("stopReason") is not None and last_stop_reason is None:
                            last_stop_reason = str(m.get("stopReason"))
                        if m.get("errorMessage") and last_error_message is None:
                            last_error_message = str(m.get("errorMessage"))
                        if seen_assistant_messages > 0 or txt:
                            break

    thinking_chars_total = sum(
        int(m.get("thinking_chars") or 0)
        for m in final_messages
        if isinstance(m, dict)
    )
    return {
        "final_raw_text": latest_assistant_text,
        "usage": usage_totals,
        "pi_turns": pi_turns,
        "thinking_chars_total": thinking_chars_total,
        "tool_execution_count": tool_execution_count,
        "tool_errors": tool_errors,
        "stop_reason": last_stop_reason,
        "error_message": last_error_message,
        "parse_errors": parse_errors,
        "messages": final_messages,
    }


class PiRCAAgent:
    """Runs our 5-tool RCA harness inside ``@earendil-works/pi-coding-agent``."""

    agent_name = "pi_harness"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        model_name: str = "student",
        max_steps: int = 12,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        context_window: int = 16384,
        max_context_chars: int = 22000,
        enable_thinking: bool = False,
        system_prompt: str = SYSTEM_PROMPT,
        timeout_seconds: float = 240.0,
        pi_command: Optional[Sequence[str]] = None,
        extension_path: Optional[Path] = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.api_key = str(api_key)
        self.model_name = str(model_name)
        self.max_steps = int(max_steps)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.context_window = int(context_window)
        self.max_context_chars = int(max_context_chars)
        self.enable_thinking = bool(enable_thinking)
        self.system_prompt = system_prompt
        self.timeout_seconds = float(timeout_seconds)
        self.pi_command = list(pi_command) if pi_command is not None else resolve_pi_command()
        self.extension_path = Path(extension_path) if extension_path is not None else DEFAULT_EXTENSION_PATH
        if not self.extension_path.is_file():
            raise FileNotFoundError(f"Pi extension not found: {self.extension_path}")

    def run_case(
        self,
        adapter: BaseBenchmarkAdapter,
        case: RCACase,
        *,
        seed: int = 0,
    ) -> AgentTrajectory:
        """Execute a benchmark case through isolated ``pi --mode json``."""
        t0 = time.perf_counter()

        toolbox = RCAToolbox(adapter, case)
        user_prompt = build_user_prompt(case)

        with _LocalToolboxBridge(toolbox) as bridge, tempfile.TemporaryDirectory(prefix="rca_pi_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            agent_dir = tmp_root / "agent_dir"
            work_dir = tmp_root / "work_dir"
            agent_dir.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)

            sys_prompt_path = tmp_root / "system_prompt.txt"
            sys_prompt_path.write_text(self.system_prompt, encoding="utf-8", newline="\n")

            env = os.environ.copy()
            env["PI_CODING_AGENT_DIR"] = str(agent_dir)
            env["PI_OFFLINE"] = "1"
            env["RCA_VLLM_BASE_URL"] = self.base_url
            env["RCA_VLLM_API_KEY"] = self.api_key
            env["RCA_VLLM_MODEL"] = self.model_name
            env["RCA_TOOL_BRIDGE_URL"] = bridge.url
            env["RCA_MAX_STEPS"] = str(self.max_steps)
            env["RCA_TEMPERATURE"] = str(self.temperature)
            env["RCA_SEED"] = str(int(seed))
            env["RCA_MAX_TOKENS"] = str(self.max_tokens)
            env["RCA_CONTEXT_WINDOW"] = str(self.context_window)
            env["RCA_MAX_CONTEXT_CHARS"] = str(self.max_context_chars)
            env["RCA_ENABLE_THINKING"] = "1" if self.enable_thinking else "0"

            cmd = [
                *self.pi_command,
                "--mode",
                "json",
                "--provider",
                "rca-vllm",
                "--model",
                self.model_name,
                "--thinking",
                "medium" if self.enable_thinking else "off",
                "--system-prompt",
                str(sys_prompt_path),
                "-ne",
                "-ns",
                "-np",
                "-nc",
                "--no-mcp",
                "--no-themes",
                "--no-builtin-tools",
                "--no-session",
                "--offline",
                "-e",
                str(self.extension_path),
            ]

            proc = subprocess.run(
                cmd,
                input=user_prompt,
                text=True,
                capture_output=True,
                cwd=str(work_dir),
                env=env,
                timeout=self.timeout_seconds,
                encoding="utf-8",
                errors="replace",
            )

            parsed = parse_pi_json_events(proc.stdout)
            if proc.returncode != 0 and not parsed["final_raw_text"]:
                raise RuntimeError(
                    f"pi exited with code {proc.returncode}: "
                    f"error={parsed['error_message']!r} stderr={proc.stderr.strip()[:500]}"
                )
            if parsed["stop_reason"] in {"error", "aborted"}:
                raise RuntimeError(
                    f"pi stopped with reason={parsed['stop_reason']}: {parsed['error_message']}"
                )

            evidence_steps = list(bridge.records)

        decision = parse_decision_output(parsed["final_raw_text"], case)

        return AgentTrajectory(
            case_id=case.case_id,
            benchmark=case.benchmark,
            system=case.system,
            agent_name=self.agent_name,
            model_name=self.model_name,
            seed=seed,
            evidence_steps=evidence_steps,
            decision_output=decision,
            messages=parsed["messages"],
            usage=parsed["usage"],
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            metadata={
                "harness": "pi-coding-agent",
                "enable_thinking": self.enable_thinking,
                "thinking_chars_total": parsed["thinking_chars_total"],
                "pi_returncode": proc.returncode,
                "pi_turns": parsed["pi_turns"],
                "tool_execution_count": parsed["tool_execution_count"],
                "tool_errors": parsed["tool_errors"],
                "stop_reason": parsed["stop_reason"],
                "error_message": parsed["error_message"],
                "parse_errors": parsed["parse_errors"],
            },
        )
