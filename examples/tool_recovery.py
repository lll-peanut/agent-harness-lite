"""Offline demo: bad arguments -> model repair -> transient timeout -> success."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from agent_harness import Agent, ModelResponse, ScriptedModel, Tool, ToolRegistry
from agent_harness.model import ToolCall


def main():
    calls = 0

    def weather(city, unit="C"):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("simulated network failure")
        return {"city": city, "temperature": 25 if unit == "C" else 77, "unit": unit}

    registry = ToolRegistry()
    registry.register(Tool(
        name="weather",
        description="查询城市当前温度。仅用于天气查询。",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称，例如北京"},
                "unit": {"type": "string", "enum": ["C", "F"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        handler=weather, timeout_seconds=2, idempotent=True,
        max_attempts=3, initial_delay=0.05,
        result_validator=lambda value: "temperature" in value,
    ))
    model = ScriptedModel([
        ModelResponse(tool_calls=[ToolCall("a", "weather", {"city": 123})]),
        ModelResponse(tool_calls=[ToolCall("b", "weather", {"city": "北京"})]),
        ModelResponse(text="模拟天气数据为北京 25°C。"),
    ])
    agent = Agent(model, registry)
    answer = agent.run("北京多少度？")
    for event in agent.trace.events:
        if event.event_type == "tool_result":
            info = event.metadata
            print(f"第 {event.turn} 轮  {info['tool']}  {event.error or event.status}  "
                  f"执行 {info['attempts']} 次  总耗时 {event.duration_ms:.2f} ms")
            for step in info["history"]:
                print(f"  第 {step['attempt']} 次  {step.get('error', '成功')}  "
                      f"{step['duration_ms']:.2f} ms  退避 {step.get('delay_seconds', 0)} s")
    print(answer)
    agent.session.close()


if __name__ == "__main__":
    main()
