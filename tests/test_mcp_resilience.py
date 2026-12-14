"""Tests for MCP crash resilience (handwritten_agent_runtime/mcp_client.py).

The fixture server (tests/fixture_mcp_unstable_server.py) dies
mid-call, hangs forever, or exits before the handshake. The client
must turn all of that into clean McpErrors — no hang, no bare
BrokenPipeError — and the agent loop must survive a dead server the
way it survives any other tool failure: an error tool message the
model can react to.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from handwritten_agent_runtime.mcp_client import McpError, McpStdioClient, register_mcp_tools
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry

UNSTABLE_SERVER = Path(__file__).parent / "fixture_mcp_unstable_server.py"


def _client(mode: str, timeout: float = 5.0) -> McpStdioClient:
    return McpStdioClient(
        [sys.executable, str(UNSTABLE_SERVER), mode],
        request_timeout_s=timeout,
    )


def test_server_exiting_immediately_fails_start_cleanly():
    client = _client("exit-now")
    with pytest.raises(McpError):
        client.start()
    client.close()


def test_missing_server_binary_fails_start_cleanly():
    client = McpStdioClient(["/nonexistent/mcp-server-binary-xyz"])
    with pytest.raises(McpError, match="failed to start"):
        client.start()
    client.close()


def test_server_dying_mid_call_surfaces_mcp_error_and_breaks():
    client = _client("die-on-call")
    try:
        client.start()
        assert [t["name"] for t in client.list_tools()] == ["ping"]
        started = time.monotonic()
        with pytest.raises(McpError, match="closed the connection"):
            client.call_tool("ping", {"text": "hi"})
        assert time.monotonic() - started < 5  # EOF is immediate
        assert client.broken
        # a broken client fails fast instead of blocking on a dead pipe
        started = time.monotonic()
        with pytest.raises(McpError, match="broken"):
            client.call_tool("ping", {"text": "hi again"})
        assert time.monotonic() - started < 2
    finally:
        client.close()


def test_hanging_server_times_out_instead_of_blocking_forever():
    client = _client("hang-on-call", timeout=1.5)
    try:
        client.start()
        assert [t["name"] for t in client.list_tools()] == ["ping"]
        started = time.monotonic()
        with pytest.raises(McpError, match="timed out"):
            client.call_tool("ping", {"text": "hi"})
        elapsed = time.monotonic() - started
        assert 1.0 < elapsed < 10  # the timeout fired, nothing hung
        assert client.broken
    finally:
        client.close()


def test_agent_run_survives_an_mcp_server_crash():
    client = _client("die-on-call")
    registry = ToolRegistry()
    try:
        client.start()
        names = register_mcp_tools(
            registry, client, prefix="", approval_required=False
        )
        assert names == ["ping"]
        script = [
            {"tool_calls": [{"name": "ping", "arguments": {"text": "hi"}}]},
            "The ping tool failed, so I cannot verify — reporting that.",
        ]
        agent = Agent(
            model=ScriptedModel(script),
            registry=registry,
            tool_timeout_s=20,
        )
        started = time.monotonic()
        result = agent.run("Ping the server please.")
        elapsed = time.monotonic() - started
    finally:
        client.close()
    assert elapsed < 20  # the run did not hang on the dead server
    assert result.stop_reason == "final_answer"
    assert result.answer is not None and "failed" in result.answer
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0].is_error
    assert "MCP" in tool_messages[0].content
    assert any(
        e.kind == "tool_error" and "MCP" in e.detail for e in result.trace
    )


def test_chatty_server_cannot_extend_the_request_deadline():
    """Notifications are not answers: a server that keeps sending
    progress notifications but never responds must still hit the
    request timeout, measured from when the request was sent."""
    client = _client("chatty-on-call", timeout=1.0)
    outcome: dict = {}

    def call() -> None:
        try:
            client.call_tool("ping", {"text": "hi"})
            outcome["error"] = None
        except McpError as exc:
            outcome["error"] = exc

    try:
        client.start()
        started = time.monotonic()
        worker = threading.Thread(target=call, daemon=True)
        worker.start()
        worker.join(timeout=8)
        elapsed = time.monotonic() - started
        assert not worker.is_alive(), "call_tool kept waiting past its deadline"
        assert isinstance(outcome.get("error"), McpError)
        assert "timed out" in str(outcome["error"])
        assert elapsed < 3
        assert client.broken
    finally:
        client.close()
