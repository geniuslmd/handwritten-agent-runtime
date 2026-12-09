"""A tiny fixture MCP server used by the MCP bridge tests.

Pure standard library: newline-delimited JSON-RPC 2.0 over stdio,
implementing initialize / tools/list / tools/call with two tools:

- ``add(a, b)`` — returns the sum as text
- ``shout(text)`` — returns the text upper-cased

Run standalone:  python tests/fixture_mcp_server.py
"""

from __future__ import annotations

import json
import sys

TOOLS = [
    {
        "name": "add",
        "description": "Add two integers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "shout",
        "description": "Upper-case a text string.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
]


def call_tool(name: str, arguments: dict) -> str:
    if name == "add":
        return str(int(arguments["a"]) + int(arguments["b"]))
    if name == "shout":
        return str(arguments["text"]).upper()
    raise ValueError(f"unknown tool: {name}")


def handle(message: dict) -> dict | None:
    method = message.get("method")
    request_id = message.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fixture-mcp-server", "version": "0.1.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = message.get("params", {})
        try:
            text = call_tool(params.get("name", ""), params.get("arguments", {}))
            result = {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as exc:
            result = {
                "content": [{"type": "text", "text": f"error: {exc}"}],
                "isError": True,
            }
        return {"jsonrpc": "2.0", "id": request_id, "result": result}
    if request_id is None:
        return None  # a notification; nothing to send back
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle(message)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
