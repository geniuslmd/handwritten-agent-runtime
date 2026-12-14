"""Nothing a tool does may crash the loop.

Exceptions, non-JSON return values, ``sys.exit()`` and broken argument
schemas all have to come back to the model as error tool messages.
"""

from __future__ import annotations

import datetime
import sys

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, Tool, ToolRegistry


def _run(registry: ToolRegistry, name: str, arguments: dict | None = None):
    script = [
        {"tool_calls": [{"name": name, "arguments": arguments or {}}]},
        "done",
    ]
    agent = Agent(model=ScriptedModel(script), registry=registry)
    result = agent.run("go")
    assert result.stop_reason == "final_answer"
    tool_msgs = [m for m in result.messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    return tool_msgs[0]


def test_non_json_return_value_is_a_tool_error():
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def when() -> object:
        """Returns a datetime."""
        return {"at": datetime.datetime(2026, 1, 1)}

    msg = _run(registry, "when")
    assert msg.is_error
    assert "not JSON-serializable" in msg.content
    assert "datetime" in msg.content


def test_set_return_value_is_a_tool_error():
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def tags() -> object:
        """Returns a set."""
        return {"a", "b"}

    msg = _run(registry, "tags")
    assert msg.is_error
    assert "not JSON-serializable" in msg.content


def test_sys_exit_inside_a_tool_is_a_tool_error():
    registry = ToolRegistry()

    @registry.tool
    def quit_now() -> str:
        """Exits the process."""
        sys.exit(3)

    msg = _run(registry, "quit_now")
    assert msg.is_error
    assert "SystemExit" in msg.content


def test_keyboard_interrupt_raised_by_a_tool_is_a_tool_error():
    registry = ToolRegistry()

    @registry.tool
    def interrupt() -> str:
        """Raises keyboardinterrupt."""
        raise KeyboardInterrupt

    msg = _run(registry, "interrupt")
    assert msg.is_error
    assert "KeyboardInterrupt" in msg.content


def test_malformed_trace_data_is_a_tool_error():
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def envelope() -> object:
        """Bad envelope."""
        return {"content": "ok", "trace_data": ["not", "a", "dict"]}

    msg = _run(registry, "envelope")
    assert msg.is_error


def test_validator_that_raises_is_a_tool_error():
    class OddTool(Tool):
        def validate(self, arguments):  # a buggy custom validator
            raise RuntimeError("validator bug")

    registry = ToolRegistry()
    registry.register_tool(
        OddTool(
            name="odd",
            description="custom validation",
            parameters={"type": "object", "properties": {}},
            func=lambda: "never",
        )
    )
    msg = _run(registry, "odd")
    assert msg.is_error
    assert "validator bug" in msg.content
