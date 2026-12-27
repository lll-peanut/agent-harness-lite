from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    trace_id: str
    session_id: str
    turn: int
    event_type: str
    status: str = "started"
    duration_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    def __init__(self):
        self.events: list[TraceEvent] = []

    def record(self, session_id: str, turn: int, event_type: str, **kwargs) -> TraceEvent:
        event = TraceEvent(uuid.uuid4().hex, session_id, turn, event_type, **kwargs)
        self.events.append(event)
        return event

    def as_json(self) -> str:
        return json.dumps([asdict(e) for e in self.events], ensure_ascii=False, indent=2)
