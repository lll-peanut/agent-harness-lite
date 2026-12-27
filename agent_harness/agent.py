from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .context import ContextManager
from .model import ModelClient
from .session import SQLiteSession
from .tools import ToolRegistry
from .trace import TraceRecorder


@dataclass
class AgentConfig:
    max_turns: int = 8
    session_id: str = "default"
    system_prompt: str = "你是一个可靠的助手。需要信息时调用工具，完成任务后给出简洁答案。"


class Agent:
    def __init__(self, model: ModelClient, tools: ToolRegistry | None = None,
                 session: SQLiteSession | None = None, context: ContextManager | None = None,
                 trace: TraceRecorder | None = None, config: AgentConfig | None = None):
        self.model = model
        self.tools = tools or ToolRegistry()
        self.session = session or SQLiteSession(":memory:")
        self.context = context or ContextManager()
        self.trace = trace or TraceRecorder()
        self.config = config or AgentConfig()

    def run(self, user_input: str) -> str:
        sid = self.config.session_id
        messages = self.session.load(sid)
        if not messages:
            self.session.append(sid, {"role": "system", "content": self.config.system_prompt})
            messages = self.session.load(sid)
        self.session.append(sid, {"role": "user", "content": user_input})
        messages.append({"role": "user", "content": user_input})
        self.trace.record(sid, 0, "agent_start", metadata={"input_chars": len(user_input)})

        for turn in range(1, self.config.max_turns + 1):
            prompt, compacted = self.context.build(messages)
            if compacted:
                self.trace.record(sid, turn, "context_compaction", status="finished")
            self.trace.record(sid, turn, "model_request", metadata={"message_count": len(prompt)})
            try:
                response = self.model.generate(prompt, self.tools.schemas())
            except Exception as exc:
                self.trace.record(sid, turn, "agent_error", status="failed", error=str(exc))
                raise
            self.trace.record(sid, turn, "model_response", status="finished",
                              input_tokens=response.usage.input_tokens,
                              output_tokens=response.usage.output_tokens,
                              metadata={"finish_reason": response.finish_reason,
                                        "tool_call_count": len(response.tool_calls)})
            if not response.tool_calls:
                text = response.text or ""
                msg = {"role": "assistant", "content": text}
                self.session.append(sid, msg)
                messages.append(msg)
                self.trace.record(sid, turn, "agent_finish", status="finished")
                return text

            assistant_msg = {"role": "assistant", "content": response.text or "",
                             "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in response.tool_calls]}
            self.session.append(sid, assistant_msg)
            messages.append(assistant_msg)
            for call in response.tool_calls:
                self.trace.record(sid, turn, "tool_call", metadata={"tool": call.name, "call_id": call.id})
                try:
                    result = self.tools.invoke(call.name, call.arguments)
                    status, error = "finished", None
                except Exception as exc:
                    result, status, error = {"error": str(exc)}, "failed", str(exc)
                result_msg = {"role": "tool", "tool_call_id": call.id, "name": call.name,
                              "content": json.dumps(result, ensure_ascii=False)}
                self.session.append(sid, result_msg)
                messages.append(result_msg)
                self.trace.record(sid, turn, "tool_result", status=status, error=error,
                                  metadata={"tool": call.name, "call_id": call.id})

        self.trace.record(sid, self.config.max_turns, "agent_error", status="failed",
                          error="maximum turns exceeded")
        raise RuntimeError("maximum agent turns exceeded")
