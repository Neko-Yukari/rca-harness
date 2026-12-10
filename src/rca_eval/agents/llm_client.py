"""OpenAI-compatible LLM client wrapper (vLLM / OpenAI API) with Qwen3/Qwen3.8 support."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)


def strip_thinking_tags(text: str) -> str:
    """Remove Qwen3/Qwen3.8 ``<think>...</think>`` blocks (closed or unclosed) before JSON/tool parsing."""
    cleaned = _THINK_BLOCK_RE.sub("", str(text or ""))
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    raw_content: str = ""
    finish_reason: str = "stop"
    reasoning_content: str = ""


class LLMClient(Protocol):
    """Minimal chat-completion protocol allowing vLLM, OpenAI API, or deterministic test mocks."""

    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.6,
        seed: Optional[int] = None,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


def _safe_parse_json_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    text = str(raw_args or "{}").strip()
    try:
        loaded = json.loads(text)
        return loaded if isinstance(loaded, dict) else {"value": loaded}
    except json.JSONDecodeError:
        return {}


def _message_char_len(msg: dict[str, Any]) -> int:
    total = len(str(msg.get("content") or ""))
    if msg.get("tool_calls"):
        total += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


def trim_messages_to_char_budget(
    messages: list[dict[str, Any]],
    *,
    max_context_chars: int = 22000,
    keep_recent_messages: int = 4,
    compressed_tool_chars: int = 260,
) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` compressed to stay within ``max_context_chars``.

    Preserves ``messages[0]`` (system), ``messages[1]`` (initial incident query), and the
    most recent ``keep_recent_messages`` turns; progressively compresses the oldest ``tool``
    or ``Executor observation:`` turns first so vLLM never hits 400 context overflow.
    """
    if max_context_chars <= 0 or not messages:
        return [dict(m) for m in messages]

    out = [dict(m) for m in messages]
    total = sum(_message_char_len(m) for m in out)
    if total <= max_context_chars:
        return out

    protected_tail = max(0, len(out) - keep_recent_messages)

    # Pass 1: compress older tool / executor observation messages (index 2 .. protected_tail-1)
    for idx in range(2, protected_tail):
        if total <= max_context_chars:
            break
        role = str(out[idx].get("role", "")).lower()
        content = str(out[idx].get("content") or "")
        is_obs = role == "tool" or content.startswith("Executor observation:")
        if is_obs and len(content) > compressed_tool_chars + 40:
            new_content = content[:compressed_tool_chars] + "...[compressed]"
            total -= len(content) - len(new_content)
            out[idx]["content"] = new_content

    # Pass 2: if still over budget, compress any remaining middle messages (assistant/user)
    for idx in range(2, protected_tail):
        if total <= max_context_chars:
            break
        content = str(out[idx].get("content") or "")
        if len(content) > 160:
            new_content = content[:120] + "...[compressed]"
            total -= len(content) - len(new_content)
            out[idx]["content"] = new_content

    # Pass 3: last-resort compression of oldest tail tool outputs (preserving system/user)
    for idx in range(protected_tail, len(out)):
        if total <= max_context_chars:
            break
        role = str(out[idx].get("role", "")).lower()
        content = str(out[idx].get("content") or "")
        if role == "tool" and len(content) > compressed_tool_chars + 40:
            new_content = content[:compressed_tool_chars] + "...[compressed]"
            total -= len(content) - len(new_content)
            out[idx]["content"] = new_content

    return out


def _is_non_retryable_bad_request(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 400:
        return True
    cls_name = type(exc).__name__.lower()
    if "badrequest" in cls_name:
        return True
    msg = str(exc)
    return "Error code: 400" in msg or "status_code=400" in msg


class OpenAICompatClient:
    """OpenAI-compatible client targeting local/Colab vLLM servers or hosted APIs."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        max_retries: int = 3,
        enable_thinking: bool = False,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.extra_body = dict(extra_body or {})

        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.6,
        seed: Optional[int] = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = int(seed)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        eb = dict(self.extra_body)
        eb.setdefault("chat_template_kwargs", {"enable_thinking": bool(self.enable_thinking)})
        if eb:
            kwargs["extra_body"] = eb

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                msg = choice.message
                raw_text = msg.content or ""
                reasoning_text = str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "")
                clean_text = strip_thinking_tags(raw_text)

                parsed_calls: list[LLMToolCall] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        parsed_calls.append(
                            LLMToolCall(
                                id=str(getattr(tc, "id", f"call_{len(parsed_calls)}")),
                                name=str(tc.function.name),
                                arguments=_safe_parse_json_args(tc.function.arguments),
                            )
                        )

                usage_dict: dict[str, int] = {}
                if getattr(resp, "usage", None) is not None:
                    usage_dict = {
                        "prompt_tokens": int(resp.usage.prompt_tokens or 0),
                        "completion_tokens": int(resp.usage.completion_tokens or 0),
                        "total_tokens": int(resp.usage.total_tokens or 0),
                    }

                return LLMResponse(
                    content=clean_text,
                    tool_calls=parsed_calls,
                    usage=usage_dict,
                    raw_content=raw_text,
                    finish_reason=str(choice.finish_reason or "stop"),
                    reasoning_content=reasoning_text,
                )
            except Exception as exc:
                if _is_non_retryable_bad_request(exc):
                    raise
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"OpenAICompatClient failed after {self.max_retries} retries: {last_err}")
