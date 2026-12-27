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
        recent = messages[-6:]
        return system + [{"role": "system", "content": "较早历史已省略，请以最近消息为准。"}] + recent, True
