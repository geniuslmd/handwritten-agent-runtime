"""Command-line demo for the hand-written agent runtime.

Usage:
    python -m handwritten_agent_runtime.cli
        Run the offline scripted scenario and print the full step trace.

    python -m handwritten_agent_runtime.cli --ollama "What is 12 * (3 + 4)?"
        Run the same runtime against a local Ollama model.
"""

from __future__ import annotations

import argparse
import sys

from .models import OllamaModel, ScriptedModel
from .runtime import Agent, format_trace
from .tools import build_registry

SYSTEM_PROMPT = (
    "You are a small assistant with three tools: calculator (arithmetic), "
    "unit_convert (length/weight/temperature) and kb_search (a tiny built-in "
    "knowledge base). Use a tool whenever the question needs a calculation, "
    "a conversion, or facts from the knowledge base. If a tool returns an "
    "error, read it and adapt. Answer concisely."
)


def run_scripted() -> int:
    """Deterministic demo: one run that uses all three tools in sequence."""
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "12 * (3 + 4)"}}]},
        {"tool_calls": [{"name": "unit_convert",
                         "arguments": {"value": 5, "from_unit": "km", "to_unit": "mi"}}]},
        {"tool_calls": [{"name": "kb_search",
                         "arguments": {"query": "why do agents need stop conditions"}}]},
        "12 * (3 + 4) = 84; 5 km is about 3.11 miles; and the knowledge base "
        "says agents need stop conditions so a model cannot request tools "
        "forever — hitting the step limit is a normal stopped state.",
    ]
    agent = Agent(model=ScriptedModel(script), registry=build_registry())
    result = agent.run(
        "Compute 12 * (3 + 4), convert 5 km to miles, and tell me why "
        "agents need stop conditions.",
        system_prompt=SYSTEM_PROMPT,
    )
    print(format_trace(result.trace))
    print(f"\nstop_reason: {result.stop_reason}")
    print(f"answer: {result.answer}")
    return 0


def run_approval_demo() -> int:
    """Show the approval hook: calculator is marked approval_required and
    every call asks on stdin before it may execute."""
    from .runtime import ToolRegistry
    from .tools import calculator

    registry = ToolRegistry()
    registry.tool(approval_required=True)(calculator)

    def ask(call) -> bool:
        answer = input(f"Approve {call.name}({call.arguments})? [y/N] ")
        return answer.strip().lower() == "y"

    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "7 * 6"}}]},
        "The calculator says 7 * 6 = 42 (or it was denied — see the trace).",
    ]
    agent = Agent(
        model=ScriptedModel(script), registry=registry, approval_callback=ask
    )
    result = agent.run("What is 7 * 6?")
    print(format_trace(result.trace))
    print(f"\nstop_reason: {result.stop_reason}")
    print(f"answer: {result.answer}")
    return 0


def run_ollama(question: str, model_name: str) -> int:
    agent = Agent(
        model=OllamaModel(model=model_name),
        registry=build_registry(),
        max_steps=8,
        tool_timeout_s=10.0,
    )
    result = agent.run(question, system_prompt=SYSTEM_PROMPT)
    print(format_trace(result.trace))
    print(f"\nstop_reason: {result.stop_reason}")
    print(f"answer: {result.answer}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ollama",
        metavar="QUESTION",
        help="run against a local Ollama server with this question",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b-instruct",
        help="Ollama model name (default: qwen2.5:3b-instruct)",
    )
    parser.add_argument(
        "--approval-demo",
        action="store_true",
        help="run the approval-hook demo (asks on stdin before tool calls)",
    )
    args = parser.parse_args(argv)
    if args.approval_demo:
        return run_approval_demo()
    if args.ollama:
        return run_ollama(args.ollama, args.model)
    return run_scripted()


if __name__ == "__main__":
    sys.exit(main())
