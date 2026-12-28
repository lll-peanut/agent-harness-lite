from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable


class InvalidArguments(ValueError):
    """Safe to show to the model. Never include argument values."""


def validate(value: Any, schema: dict, path: str = "arguments") -> None:
    """Small JSON Schema subset used by the local tools."""
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "integer": int,
             "number": (int, float), "boolean": bool, "null": type(None)}
    if kind is not None and (not isinstance(value, types[kind]) or
                             (kind in ("number", "integer") and isinstance(value, bool))):
        raise InvalidArguments(f"{path} must be {kind}")
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidArguments(f"{path} must be finite")
    if "enum" in schema and not any(value == item and isinstance(value, bool) == isinstance(item, bool)
                                    for item in schema["enum"]):
        raise InvalidArguments(f"{path} must match an enum option")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise InvalidArguments(f"{path}.{key} is required")
        for key, item in value.items():
            if key in props:
                validate(item, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise InvalidArguments(f"{path} contains an unexpected field")
    elif isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{index}]")


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    timeout_seconds: float = 30
    idempotent: bool = False
    max_attempts: int = 3
    initial_delay: float = 1
    result_validator: Callable[[Any], bool] | None = None

    def __post_init__(self):
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if not math.isfinite(self.initial_delay) or self.initial_delay < 0:
            raise ValueError("initial_delay must be non-negative and finite")

    def check(self, arguments: Any) -> None:
        if not isinstance(arguments, dict):
            raise InvalidArguments("arguments must be a JSON object")
        validate(arguments, self.parameters)
        try:
            signature = inspect.signature(self.handler)
        except (ValueError, TypeError):
            return  # Some builtins have no Python signature.
        try:
            signature.bind(**arguments)
        except TypeError:
            raise InvalidArguments("arguments do not match the tool signature") from None


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in self._tools.values()]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def invoke(self, name: str, arguments: dict[str, Any]) -> Any:
        from .executor import execute
        return execute(self.get(name), arguments)
