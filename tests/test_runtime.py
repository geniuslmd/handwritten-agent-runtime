"""Deterministic tests for the hand-written agent loop.

Everything runs against ScriptedModel, so no network and no LLM are
involved; the loop's behaviour is fully reproducible.
"""

from __future__ import annotations

from handwritten_agent_runtime.models import AlwaysToolModel, ScriptedModel
from handwritten_agent_runtime.runtime import Agent
from handwritten_agent_runtime.tools import build_registry


def make_agent(script, **kwargs) -> Agent:
    return Agent(model=ScriptedModel(script), registry=build_registry(), **kwargs)


def tool_messages(result):
    return [m for m in result.messages if m.role == "tool"]


# (1) direct answer, no tool call -------------------------------------------


def test_direct_answer_without_tool_call():
    result = make_agent(["Hello! No tools needed."]).run("Say hi")
    assert result.stop_reason == "final_answer"
    assert result.answer == "Hello! No tools needed."
    assert result.steps == 1
    assert tool_messages(result) == []


# (2) single tool call, then final answer -----------------------------------


def test_single_tool_call_then_answer():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "6 * 7"}}]},
        "6 * 7 = 42",
    ]
    result = make_agent(script).run("What is 6 * 7?")
    assert result.stop_reason == "final_answer"
    assert result.answer == "6 * 7 = 42"
    tools = tool_messages(result)
    assert len(tools) == 1
    assert tools[0].content == "42"
    assert tools[0].is_error is False


# (3) two-tool chain in one run ---------------------------------------------


def test_two_tool_chain():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "100 / 4"}}]},
        {"tool_calls": [{"name": "unit_convert",
                         "arguments": {"value": 25, "from_unit": "km", "to_unit": "mi"}}]},
        "100 / 4 = 25, and 25 km is about 15.53 miles.",
    ]
    result = make_agent(script).run("Divide 100 by 4, then convert that many km to miles")
    assert result.stop_reason == "final_answer"
    tools = tool_messages(result)
    assert len(tools) == 2
    assert tools[0].content == "25"
    assert "15.5343" in tools[1].content
    kinds = [e.kind for e in result.trace]
    assert kinds.count("tool_result") == 2


# (4) tool error reaches the model, loop survives ----------------------------


def test_tool_error_is_returned_and_loop_survives():
    script = [
        # division by zero -> the tool raises, runtime converts to a message
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1 / 0"}}]},
        "That division is impossible, so the answer is: undefined.",
    ]
    model = ScriptedModel(script)
    result = Agent(model=model, registry=build_registry()).run("What is 1 / 0?")
    assert result.stop_reason == "final_answer"
    tools = tool_messages(result)
    assert len(tools) == 1
    assert tools[0].is_error is True
    assert "ZeroDivisionError" in tools[0].content
    # the model actually saw the error message on its next call
    second_call_messages = model.calls[1]
    assert any(m.is_error for m in second_call_messages)
    assert any(e.kind == "tool_error" for e in result.trace)


# (5) unknown tool ------------------------------------------------------------


def test_unknown_tool_is_an_error_message_not_a_crash():
    script = [
        {"tool_calls": [{"name": "weather", "arguments": {"city": "Tokyo"}}]},
        "I do not have a weather tool, sorry.",
    ]
    result = make_agent(script).run("Weather in Tokyo?")
    assert result.stop_reason == "final_answer"
    tools = tool_messages(result)
    assert tools[0].is_error is True
    assert "unknown tool" in tools[0].content
    assert "calculator" in tools[0].content  # available tools are listed


# (6) max_steps stop condition -----------------------------------------------


def test_max_steps_stop_condition():
    agent = Agent(
        model=AlwaysToolModel(),
        registry=build_registry(),
        max_steps=3,
    )
    result = agent.run("Keep calculating forever")
    assert result.stop_reason == "max_steps"
    assert result.stopped_by_max_steps is True
    assert result.answer is None
    assert result.steps == 3
    assert result.trace[-1].kind == "stop"
    # three tool calls happened and all succeeded; the loop just never ended
    assert len(tool_messages(result)) == 3


# (7) argument validation ------------------------------------------------------


def test_missing_required_argument_is_rejected_before_execution():
    script = [
        {"tool_calls": [{"name": "unit_convert", "arguments": {"value": 5, "from_unit": "km"}}]},
        "I forgot the target unit.",
    ]
    result = make_agent(script).run("Convert 5 km")
    tools = tool_messages(result)
    assert tools[0].is_error is True
    assert "missing required argument: to_unit" in tools[0].content


def test_wrong_argument_type_is_rejected_before_execution():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": 42}}]},
        "Expressions must be text.",
    ]
    result = make_agent(script).run("Calculate")
    tools = tool_messages(result)
    assert tools[0].is_error is True
    assert "must be of type string" in tools[0].content


# trace sanity ------------------------------------------------------------------


def test_trace_records_the_whole_run():
    script = [
        {"tool_calls": [{"name": "kb_search", "arguments": {"query": "agent loop"}}]},
        "Done.",
    ]
    result = make_agent(script).run("What is an agent loop?")
    kinds = [e.kind for e in result.trace]
    assert kinds[0] == "model_call"
    assert "tool_call" in kinds and "tool_result" in kinds
    assert kinds[-1] == "stop"
