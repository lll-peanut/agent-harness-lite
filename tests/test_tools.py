import json
import threading
import unittest
from io import BytesIO
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from agent_harness import Agent, ScriptedModel, Tool, ToolRegistry
from agent_harness.context import ContextManager
from agent_harness.evals import EvalCase, run_evals
from agent_harness.model import ModelResponse, OpenAICompatibleModel, ToolCall
from agent_harness.tools import InvalidArguments


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "unit": {"enum": ["C", "F"]}},
    "required": ["city"],
    "additionalProperties": False,
}


def request(cid="1", name="weather", **args):
    return ModelResponse(tool_calls=[ToolCall(cid, name, args)])


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()

    def agent(self, handler, *steps, **options):
        self.tools.register(Tool("weather", "查询天气", SCHEMA, handler, **options))
        model = ScriptedModel([*steps, ModelResponse(text="42")])
        agent = Agent(model, self.tools)
        self.addCleanup(agent.session.close)
        return agent

    def results(self, agent):
        return [json.loads(m["content"]) for m in agent.session.load("default") if m["role"] == "tool"]

    def test_invalid_args_and_unknown_tool_then_model_repair(self):
        handler = Mock(return_value=42)
        agent = self.agent(handler, request(name="wrong"), request("2"), request("3", city=1),
                           request("4", city="北京", unit="K"), request("5", city="北京", extra=True),
                           request("6", city="北京"))
        self.assertEqual(agent.run("天气"), "42")
        handler.assert_called_once_with(city="北京")
        results = self.results(agent)
        self.assertEqual([r["error"]["code"] for r in results[:-1]],
                         ["unknown_tool"] + ["invalid_arguments"] * 4)
        self.assertEqual(results[-1], 42)

    def test_nested_schema_and_signature(self):
        params = {"properties": {"xs": {"type": "array", "items": {"type": "integer"}}}}
        self.tools.register(Tool("sum", "sum", params, lambda xs: sum(xs)))
        for args in ({"xs": [True]}, {"xs": ["1"]}, {}, {"xs": [], "extra": 1}):
            with self.assertRaises(InvalidArguments):
                self.tools.invoke("sum", args)
        self.assertEqual(self.tools.invoke("sum", {"xs": [1, 2]}), 3)

    @patch("agent_harness.executor.time.sleep")
    def test_transient_retry_no_extra_model_turn(self, sleep):
        handler = Mock(side_effect=[TimeoutError("secret"), ConnectionError(), 42])
        agent = self.agent(handler, request(city="北京"), idempotent=True)
        agent.run("天气")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])
        self.assertEqual(len(agent.model.calls), 2)
        event = next(e for e in agent.trace.events if e.event_type == "tool_result")
        self.assertEqual(event.metadata["retries"], 2)
        self.assertEqual(event.metadata["history"][0]["error"], "timeout")
        self.assertGreaterEqual(event.duration_ms, 0)
        self.assertNotIn("secret", agent.trace.as_json())
        self.assertEqual(self.results(agent), [42])

    def test_retry_limit_and_false_success(self):
        handler = Mock(side_effect=TimeoutError())
        agent = self.agent(handler, request(city="北京"), idempotent=True, initial_delay=0)
        report = run_evals(lambda: agent, [EvalCase("weather", "天气", "42", ("weather",))])
        self.assertEqual(handler.call_count, 3)
        self.assertEqual(report["passed"], 0)
        self.assertEqual(self.results(agent)[0]["error"]["code"], "timeout")

    def test_write_timeout_blocks_model_replay(self):
        release = threading.Event()
        self.addCleanup(release.set)
        handler = Mock(side_effect=lambda **kwargs: release.wait(5))
        agent = self.agent(handler, request(city="北京"), request("2", city="北京"), timeout_seconds=.03)
        agent.run("天气")
        release.set()
        self.assertEqual(handler.call_count, 1)
        self.assertEqual([r["error"]["code"] for r in self.results(agent)], ["timeout", "outcome_unknown"])

    def test_permission_denied(self):
        handler = Mock(side_effect=PermissionError("private"))
        agent = self.agent(handler, request(city="北京"), idempotent=True)
        agent.run("天气")
        self.assertEqual(handler.call_count, 1)
        self.assertEqual(self.results(agent)[0]["error"]["code"], "permission_denied")

    def test_empty_result(self):
        agent = self.agent(lambda city: [], request(city="北京"), result_validator=bool)
        agent.run("天气")
        self.assertEqual(self.results(agent)[0]["error"]["code"], "invalid_result")

    @patch("agent_harness.executor.time.sleep")
    def test_http_rate_limit(self, sleep):
        error = HTTPError("https://example.org", 429, "", {"Retry-After": "4"}, None)
        handler = Mock(side_effect=[error, 42])
        agent = self.agent(handler, request(city="北京"), idempotent=True)
        agent.run("天气")
        sleep.assert_called_once_with(4)
        self.assertEqual(self.results(agent), [42])

    def test_duplicate_call_id_rejected_before_execution(self):
        handler = Mock()
        step = request(city="北京")
        step.tool_calls *= 2
        agent = self.agent(handler, step)
        with self.assertRaises(ValueError):
            agent.run("天气")
        handler.assert_not_called()

    def test_compaction_preserves_call_group(self):
        messages = [{"role": "user"}, {"role": "assistant", "tool_calls": [{}] * 7}]
        messages += [{"role": "tool"} for _ in range(7)]
        compact, _ = ContextManager(1).build(messages)
        self.assertEqual(compact[1:], messages[1:])

    @patch("agent_harness.model.urllib.request.urlopen")
    def test_wire_round_trip_with_malformed_and_valid_calls(self, urlopen):
        def response(message):
            return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

        calls = [{"id": cid, "type": "function", "function": {"name": "weather", "arguments": args}}
                 for cid, args in [("a", "{"), ("b", '{"city":"北京"}')]]
        urlopen.side_effect = [response({"tool_calls": calls}), response({"content": "晴"})]
        self.tools.register(Tool("weather", "查询天气", SCHEMA, lambda city: "晴"))
        agent = Agent(OpenAICompatibleModel("https://example.org", "mock"), self.tools)
        self.addCleanup(agent.session.close)
        self.assertEqual(agent.run("天气"), "晴")
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(body["tools"][0]["function"]["parameters"], SCHEMA)
        assistant, failed, ok = body["messages"][-3:]
        self.assertEqual(assistant["tool_calls"][0], calls[0])
        self.assertEqual(json.loads(assistant["tool_calls"][1]["function"]["arguments"]), {"city": "北京"})
        self.assertEqual([failed["tool_call_id"], ok["tool_call_id"]], ["a", "b"])
        self.assertEqual(json.loads(failed["content"])["error"]["code"], "invalid_arguments")
        self.assertEqual(json.loads(ok["content"]), "晴")
