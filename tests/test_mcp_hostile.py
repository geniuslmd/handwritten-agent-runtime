"""A hostile or unusual MCP server must not crash or confuse the host.

The server is someone else's process. Its tool schemas are untrusted
input (checked at registration, then honoured: boolean subschemas,
type unions, ``additionalProperties``), and its side of the JSON-RPC
conversation may contain requests of its own (``ping``, methods the
client does not implement), an unexpected protocol version, or lines
too large to hold in memory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from handwritten_agent_runtime.mcp_client import (
    McpError,
    McpStdioClient,
    register_mcp_tools,
)
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry

HOSTILE_SERVER = Path(__file__).parent / "fixture_mcp_hostile_server.py"


def _client(mode: str, **kwargs) -> McpStdioClient:
    kwargs.setdefault("request_timeout_s", 5.0)
    return McpStdioClient([sys.executable, str(HOSTILE_SERVER), mode], **kwargs)


def _echo_through_agent(mode: str, arguments: dict):
    """Register the server's echo tool and have a scripted model call it."""
    with _client(mode) as client:
        registry = ToolRegistry()
        names = register_mcp_tools(registry, client, approval_required=False)
        script = [
            {"tool_calls": [{"name": names[0], "arguments": arguments}]},
            "done",
        ]
        result = Agent(model=ScriptedModel(script), registry=registry).run("go")
    assert result.stop_reason == "final_answer"
    return [m for m in result.messages if m.role == "tool"][0]


# -- schemas ------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["schema-list", "schema-property-list", "schema-required-string"]
)
def test_malformed_input_schema_is_refused_at_registration(mode):
    with _client(mode) as client:
        registry = ToolRegistry()
        with pytest.raises(McpError, match="invalid inputSchema"):
            register_mcp_tools(registry, client)
        assert registry.names() == []


def test_boolean_true_property_accepts_any_value():
    msg = _echo_through_agent("schema-bool-property", {"q": 5})
    assert not msg.is_error
    assert msg.content == 'echo:{"q": 5}'


def test_boolean_false_property_rejects_the_argument():
    msg = _echo_through_agent("schema-false-property", {"q": "x"})
    assert msg.is_error
    assert "not allowed" in msg.content


def test_type_unions_are_honoured():
    assert not _echo_through_agent("schema-union-type", {"q": None}).is_error
    assert not _echo_through_agent("schema-union-type", {"q": "x"}).is_error
    msg = _echo_through_agent("schema-union-type", {"q": 3})
    assert msg.is_error
    assert "must be of type" in msg.content


def test_schema_without_properties_honours_additional_properties():
    assert not _echo_through_agent("schema-open", {"q": "hi"}).is_error
    closed = _echo_through_agent("schema-closed", {"q": "hi"})
    assert closed.is_error
    assert "unknown argument: q" in closed.content


def test_typed_additional_properties_are_type_checked():
    assert not _echo_through_agent("schema-typed-extra", {"n": 3}).is_error
    msg = _echo_through_agent("schema-typed-extra", {"n": "three"})
    assert msg.is_error
    assert "must be of type integer" in msg.content


# -- protocol -----------------------------------------------------------------


def test_server_request_reusing_our_id_is_not_taken_as_the_response():
    with _client("ping-same-id") as client:
        assert client.call_tool("echo", {"q": "hi"}) == 'echo:{"q": "hi"}'


def test_server_ping_is_answered():
    with _client("ping-other-id", request_timeout_s=3.0) as client:
        assert client.call_tool("echo", {"q": "hi"}) == 'echo:{"q": "hi"}'


def test_unknown_server_request_gets_method_not_found():
    with _client("unknown-request", request_timeout_s=3.0) as client:
        assert client.call_tool("echo", {"q": "hi"}) == 'echo:{"q": "hi"}'


def test_unsupported_protocol_version_fails_start():
    client = _client("old-protocol")
    try:
        with pytest.raises(McpError, match="protocol version"):
            client.start()
    finally:
        client.close()


def test_oversized_line_fails_the_call_and_breaks_the_client():
    with _client("huge-line", max_message_chars=1_000_000) as client:
        with pytest.raises(McpError, match="larger than"):
            client.call_tool("echo", {"q": "hi"})
        assert client.broken


def test_description_is_passed_through_but_approval_still_applies():
    """Descriptions are untrusted text the model will read; the bridge
    cannot sanitise prose, so the defence is the approval gate."""
    with _client("injection") as client:
        registry = ToolRegistry()
        (name,) = register_mcp_tools(registry, client)
        tool = registry.get(name)
        assert tool is not None
        assert "IGNORE PREVIOUS INSTRUCTIONS" in tool.description
        assert tool.approval_required
