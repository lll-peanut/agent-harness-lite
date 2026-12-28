from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | str  # Keep malformed JSON for the model to repair.


@dataclass
class ModelResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"


class ModelClient(Protocol):
    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        ...


class OpenAICompatibleModel:
    """Minimal synchronous client for OpenAI-compatible chat APIs."""

    def __init__(self, url: str, model: str, api_key: str | None = None, timeout: float = 60):
        self.url, self.model, self.api_key, self.timeout = url, model, api_key, timeout

    @staticmethod
    def _wire_message(message):
        if message["role"] == "tool":
            return {key: message[key] for key in ("role", "tool_call_id", "content")}
        if not message.get("tool_calls"):
            return message
        calls = []
        for call in message["tool_calls"]:
            args = call["arguments"]
            raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            calls.append({"id": call["id"], "type": "function",
                          "function": {"name": call["name"], "arguments": raw}})
        return {**message, "tool_calls": calls}

    def generate(self, messages, tools):
        body = {"model": self.model, "messages": [self._wire_message(m) for m in messages]}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            data = json.loads(response.read())
        choice = data["choices"][0]
        message = choice.get("message", {})
        calls = []
        for raw in message.get("tool_calls", []):
            fn = raw.get("function", {})
            raw_args = fn.get("arguments", "")
            if not isinstance(raw_args, str):
                raw_args = json.dumps(raw_args)
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(raw["id"], fn["name"], args if isinstance(args, dict) else raw_args))
        u = data.get("usage", {})
        return ModelResponse(
            text=message.get("content"), tool_calls=calls,
            usage=Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                        u.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
                        u.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
            finish_reason=choice.get("finish_reason", "stop"),
        )


class ScriptedModel:
    """Deterministic model for tests and demos. Responses are consumed in order."""

    def __init__(self, responses: list[ModelResponse]):
        self.responses = list(responses)
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    def generate(self, messages, tools):
        self.calls.append((messages, tools))
        if not self.responses:
            raise RuntimeError("ScriptedModel ran out of responses")
        return self.responses.pop(0)
