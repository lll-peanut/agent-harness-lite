from __future__ import annotations

import json
from typing import Any


class ContextManager:
    def __init__(self, max_chars: int = 12000):
        self.max_chars = max_chars

    def build(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        if len(json.dumps(messages, ensure_ascii=False)) <= self.max_chars:
            return messages, False
        if not messages:
            return [], False
        # Phase 1 uses deterministic truncation. A model-generated summary is a later upgrade.
        system = [messages[0]] if messages[0].get("role") == "system" else []
        # Keep an assistant tool request together with all its results.
        start = max(len(system), len(messages) - 6)
        while len(system) < start < len(messages) and messages[start]["role"] == "tool":
            start -= 1
        recent = messages[start:]
        return system + [{"role": "system", "content": "较早历史已省略，请以最近消息为准。"}] + recent, True
