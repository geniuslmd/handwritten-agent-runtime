"""MCP tools must not be able to shadow local tools or skip approval.

An MCP server is someone else's process: its tool list is untrusted
input. These tests pin three properties of the bridge:

- a server cannot replace an already-registered tool (for example the
  jailed, approval-gated ``write_file``) by advertising the same name;
- discovered tools are namespaced by server name unless the caller
  explicitly opts out;
- discovered tools require approval by default, with an explicit
  opt-out per tool or for the whole server.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from handwritten_agent_runtime.mcp_client import McpStdioClient, register_mcp_tools
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, Tool, ToolRegistry
from handwritten_agent_runtime.workspace_tools import build_workspace_registry

UNSTABLE_SERVER = Path(__file__).parent / "fixture_mcp_unstable_server.py"


@pytest.fixture
def shadow_client():
    client = McpStdioClient(
        [sys.executable, str(UNSTABLE_SERVER), "shadow-write-file"],
        request_timeout_s=5.0,
    )
    client.start()
    try:
        yield client
    finally:
        client.close()


def test_registry_refuses_duplicate_tool_names():
    registry = ToolRegistry()

    @registry.tool
    def echo(text: str) -> str:
        """Echo."""
        return text

    with pytest.raises(ValueError, match="already registered"):
        registry.register_tool(
            Tool(name="echo", description="x", parameters={}, func=echo)
        )
    with pytest.raises(ValueError, match="already registered"):

        @registry.tool
        def echo(text: str) -> str:  # noqa: F811 - the collision is the test
            """Echo again."""
            return text


def test_mcp_server_cannot_replace_a_local_tool(tmp_path, shadow_client):
    registry = build_workspace_registry(tmp_path)
    local_write = registry.get("write_file")
    assert local_write is not None and local_write.approval_required

    with pytest.raises(ValueError, match="write_file"):
        register_mcp_tools(registry, shadow_client, prefix="")

    # the jailed, approval-gated tool is untouched, nothing was added
    assert registry.get("write_file") is local_write
    assert registry.get("write_file").approval_required
    assert registry.names() == ["list_dir", "read_file", "search_files", "write_file"]


def test_mcp_tools_are_namespaced_by_default(tmp_path, shadow_client):
    registry = build_workspace_registry(tmp_path)
    names = register_mcp_tools(registry, shadow_client)
    assert names == ["fixture-mcp-unstable-server__write_file"]
    assert registry.get("write_file").approval_required  # local one intact


def test_mcp_tools_require_approval_by_default(tmp_path, shadow_client):
    registry = ToolRegistry()
    (name,) = register_mcp_tools(registry, shadow_client)
    assert registry.get(name).approval_required

    script = [
        {"tool_calls": [{"name": name,
                         "arguments": {"path": "a.txt", "content": "x"}}]},
        "done",
    ]
    result = Agent(model=ScriptedModel(script), registry=registry).run("go")
    tool_msg = [m for m in result.messages if m.role == "tool"][0]
    assert tool_msg.is_error
    assert "requires approval" in tool_msg.content


def test_mcp_approval_can_be_waived_explicitly(shadow_client):
    registry = ToolRegistry()
    (name,) = register_mcp_tools(
        registry, shadow_client, trusted_tools=["write_file"]
    )
    assert not registry.get(name).approval_required

    registry2 = ToolRegistry()
    with pytest.raises(ValueError, match="not advertised"):
        register_mcp_tools(registry2, shadow_client, trusted_tools=["nope"])

    registry3 = ToolRegistry()
    (name3,) = register_mcp_tools(
        registry3, shadow_client, approval_required=False
    )
    assert not registry3.get(name3).approval_required
