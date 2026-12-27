import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from agent_harness import Agent, AgentConfig, ScriptedModel, Tool, ToolRegistry
from agent_harness.model import ModelResponse, ToolCall
from agent_harness.session import SQLiteSession
from agent_harness.context import ContextManager


class HarnessTests(unittest.TestCase):
    def test_tool_loop_session_and_trace(self):
        registry = ToolRegistry()
        registry.register(Tool("add", "add", {"type": "object"}, lambda a, b: a + b))
        model = ScriptedModel([ModelResponse(tool_calls=[ToolCall("c1", "add", {"a": 2, "b": 3})]), ModelResponse(text="5")])
        with tempfile.TemporaryDirectory() as d:
            session = SQLiteSession(Path(d) / "s.db")
            agent = Agent(model, registry, session, config=AgentConfig(session_id="s1"))
            self.assertEqual(agent.run("2+3"), "5")
            self.assertEqual(len(session.load("s1")), 5)
            self.assertEqual([e.event_type for e in agent.trace.events], ["agent_start", "model_request", "model_response", "tool_call", "tool_result", "model_request", "model_response", "agent_finish"])

    def test_duplicate_tool_and_unknown_tool(self):
        registry = ToolRegistry()
        registry.register(Tool("x", "x", {"type": "object"}, lambda: 1))
        with self.assertRaises(ValueError):
            registry.register(Tool("x", "x", {"type": "object"}, lambda: 2))
        with self.assertRaises(KeyError):
            registry.invoke("missing", {})

    def test_max_turns(self):
        registry = ToolRegistry()
        registry.register(Tool("x", "x", {"type": "object"}, lambda: 1))
        model = ScriptedModel([ModelResponse(tool_calls=[ToolCall(str(i), "x", {})]) for i in range(3)])
        agent = Agent(model, registry, SQLiteSession(":memory:"), config=AgentConfig(max_turns=2))
        with self.assertRaises(RuntimeError):
            agent.run("loop")

    def test_context_compacts_old_messages(self):
        messages = [{"role": "system", "content": "system"}] + [
            {"role": "user", "content": "x" * 100} for _ in range(10)
        ]
        result, compacted = ContextManager(max_chars=300).build(messages)
        self.assertTrue(compacted)
        self.assertLessEqual(len(result), 8)


if __name__ == "__main__":
    unittest.main()
