"""Local Ollama chat client and deterministic mock backend for the Q4/Q5 agent."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

from dotenv import load_dotenv

from agente.rag import DEFAULT_OLLAMA_BASE_URL, is_ollama_available


DEFAULT_CHAT_MODEL = "gemma4:e2b"


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool invocation emitted by an LLM response."""

    call_id: str
    name: str
    arguments: Any


@dataclass(frozen=True)
class LLMResponse:
    """Normalized chat completion returned by a local or mock LLM backend."""

    content: str
    tool_calls: tuple[ToolCallRequest, ...]
    raw_message: dict[str, Any]
    latency_ms: float
    model: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    eval_tokens: int = 0
    eval_duration_ns: int = 0
    tokens_per_sec: float = 0.0


class LLMClient(Protocol):
    """Protocol implemented by live Ollama and deterministic mock chat clients."""

    @property
    def model_name(self) -> str: ...

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


def _parse_tool_calls(raw_calls: Any) -> tuple[ToolCallRequest, ...]:
    """Parse Ollama/OpenAI-style tool_calls objects into normalized ToolCallRequest items."""
    if not isinstance(raw_calls, list):
        return ()

    parsed: list[ToolCallRequest] = []
    for idx, entry in enumerate(raw_calls):
        if not isinstance(entry, dict):
            continue
        func = entry.get("function", {})
        if not isinstance(func, dict):
            continue
        name = str(func.get("name", "")).strip()
        raw_args = func.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                arguments: Any = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                arguments = raw_args
        else:
            arguments = raw_args
        call_id = str(entry.get("id") or f"call_{idx + 1}")
        parsed.append(ToolCallRequest(call_id=call_id, name=name, arguments=arguments))
    return tuple(parsed)


class OllamaChatClient:
    """Native Ollama /api/chat client supporting deterministic temperature and tool calling."""

    def __init__(
        self,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        temperature: float = 0.0,
        think: bool | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        # Disable hidden thinking on Gemma 4 by default so tool-calling turns stay fast on 4 GB VRAM.
        self.think = False if (think is None and "gemma4" in model.lower()) else think
        self.timeout = timeout

    @property
    def model_name(self) -> str:
        """Return configured Ollama chat model name."""
        return self.model

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send chat history and optional JSON-schema tools to Ollama /api/chat."""
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": list(messages),
            "options": {"temperature": self.temperature},
        }
        if tools:
            payload["tools"] = list(tools)
        if self.think is not None:
            payload["think"] = self.think

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore").strip()
            raise ConnectionError(
                f"Ollama HTTP {exc.code} for model '{self.model}': {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise ConnectionError(
                f"Failed to call Ollama /api/chat at {self.base_url} with model '{self.model}': {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        message = data.get("message", {})
        if not isinstance(message, dict):
            message = {}
        content = str(message.get("content") or "").strip()
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        finish_reason = "tool_calls" if tool_calls else str(data.get("done_reason") or "stop")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        eval_tokens = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)
        tokens_per_sec = (
            round(eval_tokens / (eval_duration_ns / 1e9), 2)
            if eval_duration_ns > 0 and eval_tokens > 0
            else 0.0
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            raw_message=message,
            latency_ms=latency_ms,
            model=self.model,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            eval_tokens=eval_tokens,
            eval_duration_ns=eval_duration_ns,
            tokens_per_sec=tokens_per_sec,
        )


@dataclass
class ScriptedTurn:
    """Single deterministic LLM response turn for offline test suites."""

    content: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    latency_ms: float = 1.0


class ScriptedLLMClient:
    """Offline mock LLM playing scripted turns or a custom callback deterministically."""

    def __init__(
        self,
        turns: Sequence[ScriptedTurn] | None = None,
        callback: Callable[[Sequence[dict[str, Any]], Sequence[dict[str, Any]] | None], LLMResponse]
        | None = None,
        model_label: str = "mock-react-llm",
    ) -> None:
        self._turns = list(turns or ())
        self._callback = callback
        self._index = 0
        self._model_label = model_label
        self.call_history: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        """Return mock LLM identifier."""
        return self._model_label

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Return next scripted turn or delegate to deterministic callback."""
        self.call_history.append({"messages": list(messages), "tools": list(tools or ())})
        if self._callback is not None:
            return self._callback(messages, tools)
        if self._index >= len(self._turns):
            raise RuntimeError("ScriptedLLMClient ran out of scripted turns.")
        turn = self._turns[self._index]
        self._index += 1

        raw_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            raw_msg["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in turn.tool_calls
            ]
        return LLMResponse(
            content=turn.content,
            tool_calls=turn.tool_calls,
            raw_message=raw_msg,
            latency_ms=turn.latency_ms,
            model=self._model_label,
            finish_reason="tool_calls" if turn.tool_calls else "stop",
        )


def resolve_local_chat_client(
    model: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> OllamaChatClient | None:
    """Resolve the configured local Ollama chat model (default: gemma4:e2b)."""
    load_dotenv(override=False)
    resolved_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).strip()
    target_model = (model or os.getenv("LLM_MODEL") or DEFAULT_CHAT_MODEL).strip()

    if target_model and is_ollama_available(base_url=resolved_url, model=target_model):
        return OllamaChatClient(
            model=target_model,
            base_url=resolved_url,
            temperature=temperature,
        )
    return None
