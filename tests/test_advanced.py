"""Tests for the advanced runtime features:

parallel tool calls, the event stream, approval hooks, context trimming,
tool-result truncation, model retry, trace JSON export, and the MCP
client bridge (against a fixture server, plus the
langgraph-mcp-travel-agent server when TRAVEL_MCP_PROJECT_DIR points at
a checkout of it).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from handwritten_agent_runtime.mcp_client import McpStdioClient, register_mcp_tools
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, TokenBudgetContextPolicy, ToolRegistry
from handwritten_agent_runtime.tools import build_registry

FIXTURE_SERVER = Path(__file__).parent / "fixture_mcp_server.py"
# Optional live integration target: a checkout of the
# langgraph-mcp-travel-agent project. The test is skipped unless the variable points at one.
_TRAVEL_DIR_ENV = os.environ.get("TRAVEL_MCP_PROJECT_DIR")
TRAVEL_PROJECT = Path(_TRAVEL_DIR_ENV).expanduser() if _TRAVEL_DIR_ENV else None


def tool_messages(result):
    return [m for m in result.messages if m.role == "tool"]


# parallel tool calls ---------------------------------------------------------


def _slow_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def slow_add(a: int, b: int) -> str:
        """Slow addition (sleeps 0.4s)."""
        time.sleep(0.4)
        return str(a + b)

    @registry.tool(read_only=True)
    def fast_shout(text: str) -> str:
        """Fast upper-casing (sleeps 0.05s)."""
        time.sleep(0.05)
        return text.upper()

    return registry


def test_parallel_tool_calls_run_concurrently_and_stay_in_order():
    script = [
        {
            "tool_calls": [
                {"name": "slow_add", "arguments": {"a": 1, "b": 2}},
                {"name": "fast_shout", "arguments": {"text": "hi"}},
            ]
        },
        "done",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_slow_registry())
    started = time.perf_counter()
    result = agent.run("do both")
    elapsed = time.perf_counter() - started
    # serial execution would take >= 0.45s of sleeps alone plus overhead;
    # parallel execution is dominated by the slowest call (~0.4s)
    assert elapsed < 0.75
    tools = tool_messages(result)
    assert len(tools) == 2
    # request order is preserved even though fast_shout finished first
    assert tools[0].content == "3"
    assert tools[1].content == "HI"


# event stream ------------------------------------------------------------------


def test_event_stream_ordering():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "2+2"}}]},
        "4",
    ]
    agent = Agent(model=ScriptedModel(script), registry=build_registry())
    events = list(agent.run_events("What is 2+2?"))
    kinds = [e.kind for e in events]
    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_stopped"
    assert kinds.index("model_responded") < kinds.index("tool_started")
    assert kinds.index("tool_started") < kinds.index("tool_finished")
    assert kinds.index("tool_finished") < kinds.index("run_stopped")
    final = events[-1]
    assert final.result is not None
    assert final.result.stop_reason == "final_answer"
    assert final.result.answer == "4"


# approval hook -------------------------------------------------------------------


def _approval_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(approval_required=True)
    def delete_file(path: str) -> str:
        """Delete a file (sensitive; requires approval)."""
        return f"deleted {path}"

    return registry


def test_approval_denied_by_default():
    script = [
        {"tool_calls": [{"name": "delete_file", "arguments": {"path": "/tmp/x"}}]},
        "I could not delete it.",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_approval_registry())
    result = agent.run("Delete /tmp/x")
    tools = tool_messages(result)
    assert len(tools) == 1
    assert tools[0].is_error is True
    assert "denied" in tools[0].content
    assert result.stop_reason == "final_answer"
    approvals = [e for e in result.trace if e.kind == "approval"]
    assert approvals and approvals[0].data["approved"] is False


def test_approval_granted_by_callback():
    script = [
        {"tool_calls": [{"name": "delete_file", "arguments": {"path": "/tmp/x"}}]},
        "Deleted.",
    ]
    agent = Agent(
        model=ScriptedModel(script),
        registry=_approval_registry(),
        approval_callback=lambda call: True,
    )
    result = agent.run("Delete /tmp/x")
    tools = tool_messages(result)
    assert tools[0].is_error is False
    assert tools[0].content == "deleted /tmp/x"


def test_approval_events_are_streamed():
    script = [
        {"tool_calls": [{"name": "delete_file", "arguments": {"path": "/tmp/x"}}]},
        "no",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_approval_registry())
    kinds = [e.kind for e in agent.run_events("Delete /tmp/x")]
    assert "approval_requested" in kinds
    assert "approval_denied" in kinds
    assert "tool_failed" in kinds


# context policy --------------------------------------------------------------------


def test_context_trim_triggers_and_is_traced():
    script = [
        {"tool_calls": [{"name": "kb_search", "arguments": {"query": "agent loop model tool"}}]},
        {"tool_calls": [{"name": "kb_search",
                         "arguments": {"query": "tokyo rail travel yamanote"}}]},
        {"tool_calls": [{"name": "kb_search",
                         "arguments": {"query": "embeddings similarity vectors rag"}}]},
        "summary",
    ]
    policy = TokenBudgetContextPolicy(max_estimated_tokens=60)
    agent = Agent(
        model=ScriptedModel(script),
        registry=build_registry(),
        context_policy=policy,
    )
    events = list(agent.run_events("research several topics for me please"))
    kinds = [e.kind for e in events]
    assert "context_trimmed" in kinds
    result = events[-1].result
    assert result is not None
    assert result.stop_reason == "final_answer"
    trims = [e for e in result.trace if e.kind == "context_trimmed"]
    assert trims and trims[0].data["dropped"] >= 1
    # the system message is never dropped
    agent2 = Agent(
        model=ScriptedModel(["x"]),
        registry=build_registry(),
        context_policy=TokenBudgetContextPolicy(max_estimated_tokens=1),
    )
    result2 = agent2.run("hello", system_prompt="you are helpful")
    assert result2.messages[0].role == "system"


# guardrails: truncation + retry ------------------------------------------------------


def test_oversized_tool_result_is_truncated_with_marker():
    registry = ToolRegistry()

    @registry.tool
    def big_output() -> str:
        """Return a very long string."""
        return "x" * 5000

    script = [
        {"tool_calls": [{"name": "big_output", "arguments": {}}]},
        "got it",
    ]
    agent = Agent(
        model=ScriptedModel(script),
        registry=registry,
        max_tool_result_chars=100,
    )
    result = agent.run("big please")
    tools = tool_messages(result)
    assert "[truncated" in tools[0].content
    assert "5000 chars" in tools[0].content
    assert len(tools[0].content) < 300
    spans = [e for e in result.trace if e.kind == "tool_result"]
    assert spans and spans[0].data["truncated"] is True


def test_model_retry_after_transient_error():
    model = ScriptedModel(["recovered answer"], fail_times=1)
    agent = Agent(
        model=model,
        registry=build_registry(),
        model_retries=2,
        retry_backoff_s=0,
    )
    result = agent.run("hi")
    assert result.stop_reason == "final_answer"
    assert result.answer == "recovered answer"
    assert any(e.kind == "model_retry" for e in result.trace)


def test_model_error_stop_state_when_retries_exhausted():
    model = ScriptedModel(["never reached"], fail_times=10)
    agent = Agent(
        model=model,
        registry=build_registry(),
        model_retries=1,
        retry_backoff_s=0,
    )
    result = agent.run("hi")
    assert result.stop_reason == "model_error"
    assert result.answer is None


# trace JSON export ---------------------------------------------------------------------


def test_trace_exports_to_json_spans():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "3*3"}}]},
        "9",
    ]
    result = Agent(model=ScriptedModel(script), registry=build_registry()).run("3*3?")
    spans = json.loads(result.trace_json())
    assert spans, "trace must not be empty"
    for span in spans:
        for key in ("step", "kind", "name", "status", "duration_ms", "detail"):
            assert key in span
    tool_spans = [s for s in spans if s["kind"] == "tool_result"]
    assert tool_spans and tool_spans[0]["name"] == "calculator"
    assert tool_spans[0]["status"] == "ok"
    assert tool_spans[0]["duration_ms"] is not None


# MCP bridge ------------------------------------------------------------------------------


def test_mcp_fixture_tool_call_through_runtime():
    client = McpStdioClient([sys.executable, str(FIXTURE_SERVER)])
    client.start()
    try:
        registry = ToolRegistry()
        names = register_mcp_tools(registry, client)
        # namespaced by server name, approval-gated by default
        assert names == ["fixture-mcp-server__add", "fixture-mcp-server__shout"]
        assert all(registry.get(n).approval_required for n in names)
        script = [
            {"tool_calls": [{"name": "fixture-mcp-server__add",
                             "arguments": {"a": 19, "b": 23}}]},
            "19 + 23 = 42",
        ]
        approved = []
        result = Agent(
            model=ScriptedModel(script),
            registry=registry,
            approval_callback=lambda call: approved.append(call.name) or True,
        ).run("What is 19 + 23?")
        assert approved == ["fixture-mcp-server__add"]
        tools = tool_messages(result)
        assert len(tools) == 1
        assert tools[0].is_error is False
        assert tools[0].content == "42"
        assert result.answer == "19 + 23 = 42"
    finally:
        client.close()


@pytest.mark.skipif(
    TRAVEL_PROJECT is None or not (TRAVEL_PROJECT / ".venv/bin/python").exists(),
    reason="set TRAVEL_MCP_PROJECT_DIR to a langgraph-mcp-travel-agent checkout with a .venv",
)
def test_mcp_live_travel_server_tool_call():
    """Live integration: the travel project's FastMCP server, called through
    this runtime's hand-written MCP client."""
    command = [
        str(TRAVEL_PROJECT / ".venv/bin/python"),
        str(TRAVEL_PROJECT / "src/local_server.py"),
    ]
    client = McpStdioClient(command)
    client.start()
    try:
        registry = ToolRegistry()
        names = register_mcp_tools(
            registry, client, prefix="", approval_required=False
        )
        assert "station_lines" in names
        script = [
            {"tool_calls": [{"name": "station_lines", "arguments": {"station": "新宿"}}]},
            "listed",
        ]
        agent = Agent(
            model=ScriptedModel(script), registry=registry, tool_timeout_s=30
        )
        result = agent.run("Which lines serve Shinjuku?")
        tools = tool_messages(result)
        assert len(tools) == 1
        assert tools[0].is_error is False
        assert tools[0].content  # non-empty payload from the real server
    finally:
        client.close()
