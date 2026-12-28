from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .agent import Agent


@dataclass
class EvalCase:
    name: str
    user_input: str
    expected: str | Callable[[str], bool]
    required_tools: tuple[str, ...] = ()


def run_evals(factory: Callable[[], Agent], cases: list[EvalCase]) -> dict:
    """Run deterministic task cases and return simple success/latency-neutral metrics."""
    results = []
    for case in cases:
        try:
            agent = factory()
            offset = len(agent.trace.events)
            answer = agent.run(case.user_input)
            succeeded = {e.metadata["tool"] for e in agent.trace.events[offset:]
                         if e.event_type == "tool_result" and e.status == "finished"}
            missing = sorted(set(case.required_tools) - succeeded)
            passed = case.expected(answer) if callable(case.expected) else case.expected in answer
            results.append({"name": case.name, "passed": bool(passed) and not missing, "answer": answer,
                            "missing_tools": missing})
        except Exception as exc:
            results.append({"name": case.name, "passed": False, "error": str(exc)})
    return {"total": len(results), "passed": sum(r["passed"] for r in results),
            "success_rate": (sum(r["passed"] for r in results) / len(results) if results else 0),
            "results": results}
