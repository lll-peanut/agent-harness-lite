from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .context import ContextManager
from .model import ModelClient
from .executor import TRANSIENT, classify, execute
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
        uncertain = set()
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
                self.trace.record(sid, turn, "agent_error", status="failed", error=type(exc).__name__)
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

            ids = [call.id for call in response.tool_calls]
            if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
                self.trace.record(sid, turn, "agent_error", status="failed", error="invalid_call_id")
                raise ValueError("missing or duplicate tool call ID")

            assistant_msg = {"role": "assistant", "content": response.text or "",
                             "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in response.tool_calls]}
            self.session.append(sid, assistant_msg)
            messages.append(assistant_msg)
            for call in response.tool_calls:
                result = self._invoke(call, sid, turn, uncertain)
                result_msg = {"role": "tool", "tool_call_id": call.id, "name": call.name,
                              "content": json.dumps(result, ensure_ascii=False)}
                self.session.append(sid, result_msg)
                messages.append(result_msg)

        self.trace.record(sid, self.config.max_turns, "agent_error", status="failed",
                          error="maximum turns exceeded")
        raise RuntimeError("maximum agent turns exceeded")

    def _invoke(self, call, sid, turn, uncertain):
        metadata = {"tool": call.name, "call_id": call.id}
        self.trace.record(sid, turn, "tool_call", metadata=metadata)
        start = time.monotonic()
        attempts = []
        code = None
        try:
            tool = self.tools.get(call.name)
        except KeyError:
            code, message = "unknown_tool", "Choose a registered tool."
        else:
            if call.name in uncertain:
                code, message = "outcome_unknown", "Verify the previous operation before repeating it."
            else:
                try:
                    result = execute(tool, call.arguments, attempts)
                except Exception as exc:
                    code, message = classify(exc)
                    if not tool.idempotent and attempts and code not in ("permission_denied", "busy"):
                        uncertain.add(call.name)
                        message += " Outcome unknown. Do not repeat this operation. Verify its status."
                    elif code in TRANSIENT:
                        message += " No more attempts. Use another source or report failure."

        if code:
            result = {"error": {"code": code, "message": message}}
        self.trace.record(sid, turn, "tool_result", status="failed" if code else "finished",
                          error=code, duration_ms=(time.monotonic() - start) * 1000,
                          metadata={**metadata, "attempts": len(attempts),
                                    "retries": max(0, len(attempts) - 1), "history": attempts})
        return result
