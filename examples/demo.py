import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from agent_harness import Agent, AgentConfig, ScriptedModel, Tool, ToolRegistry
from agent_harness.model import ModelResponse, ToolCall, Usage
from agent_harness.session import SQLiteSession

tools = ToolRegistry()
tools.register(Tool("add", "计算两个整数之和", {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}, lambda a, b: a + b))
model = ScriptedModel([
    ModelResponse(tool_calls=[ToolCall("call-1", "add", {"a": 20, "b": 22})], usage=Usage(10, 5)),
    ModelResponse(text="结果是 42。", usage=Usage(20, 5)),
])
agent = Agent(model, tools, SQLiteSession("/tmp/agent-harness-lite-demo.db"), config=AgentConfig(session_id="demo"))
print(agent.run("20 加 22 等于多少？"))
print(f"trace events: {len(agent.trace.events)}")
