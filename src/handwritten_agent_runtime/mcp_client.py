"""A hand-written MCP client bridge (JSON-RPC over stdio).

Implements just enough of the Model Context Protocol by hand — no MCP
SDK — to use tools from an external MCP server inside this runtime:

    initialize -> notifications/initialized -> tools/list -> tools/call

Messages are newline-delimited JSON-RPC 2.0, as MCP's stdio transport
specifies. Discovered tools are registered into a
:class:`~handwritten_agent_runtime.runtime.ToolRegistry` with their server-provided
``inputSchema``, so the agent loop cannot tell them apart from local
tools — except that calls are serialized with a lock, because one stdio
pipe is a single conversation.

Failure behaviour is deliberate: a server that dies mid-session, hangs
without answering, or cannot be started at all surfaces as
:class:`McpError` — never as a hang and never as a bare
``BrokenPipeError`` escaping into the agent loop (the runtime turns it
into an error tool message, like any other tool failure). Reads run
through a daemon reader thread feeding a queue, so every request has
a real timeout (``request_timeout_s``). Once the transport breaks
(EOF, timeout, broken pipe) the client is *broken*: later requests
fail immediately with the recorded reason instead of blocking again
on a dead pipe.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from typing import Any, Optional

from .runtime import Tool, ToolRegistry

PROTOCOL_VERSION = "2024-11-05"


class McpError(RuntimeError):
    """Raised when the MCP server reports an error or misbehaves."""


class McpStdioClient:
    """A minimal MCP client talking to one server subprocess over stdio."""

    def __init__(
        self,
        command: list[str],
        client_name: str = "handwritten-agent-runtime",
        client_version: str = "0.1.0",
        request_timeout_s: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("command must not be empty")
        if request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be > 0")
        self.command = command
        self.client_name = client_name
        self.client_version = client_version
        self.request_timeout_s = request_timeout_s
        self._proc: Optional[subprocess.Popen] = None
        self._next_id = 0
        self._lock = threading.Lock()
        self._inbox: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._broken_reason: Optional[str] = None

    @property
    def broken(self) -> bool:
        """True once the transport has failed irreversibly."""
        return self._broken_reason is not None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> dict[str, Any]:
        """Spawn the server and perform the initialize handshake."""
        if self._proc is not None:
            raise McpError("client already started")
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as exc:
            raise McpError(
                f"failed to start MCP server {self.command!r}: {exc}"
            ) from exc
        self._reader = threading.Thread(
            target=self._pump, name="mcp-stdout-reader", daemon=True
        )
        self._reader.start()
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": self.client_name,
                    "version": self.client_version,
                },
            },
        )
        self._notify("notifications/initialized", {})
        return result

    def _pump(self) -> None:
        """Reader thread: move stdout lines into the inbox queue.

        Puts ``None`` on EOF or read failure so a waiting request can
        fail instead of blocking forever on a dead server.
        """
        proc = self._proc
        try:
            assert proc is not None and proc.stdout is not None
            for line in proc.stdout:
                self._inbox.put(line)
        except Exception:
            pass
        finally:
            self._inbox.put(None)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> "McpStdioClient":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- protocol ------------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        return list(result.get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool; return its text content. Raises McpError on failure."""
        with self._lock:  # one stdio pipe = one conversation at a time
            result = self._request(
                "tools/call", {"name": name, "arguments": arguments}
            )
        parts: list[str] = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        text = "\n".join(parts)
        if result.get("isError"):
            raise McpError(f"MCP tool {name} returned an error: {text}")
        return text

    # -- transport -----------------------------------------------------------

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._require_proc()
        self._fail_if_broken()
        self._next_id += 1
        request_id = self._next_id
        self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        while True:
            message = self._read_message()
            if message.get("id") != request_id:
                # a notification or someone else's response; keep reading
                continue
            if "error" in message:
                error = message["error"]
                raise McpError(
                    f"MCP {method} failed: {error.get('message', error)}"
                )
            result = message.get("result")
            if not isinstance(result, dict):
                raise McpError(f"MCP {method}: unexpected result {result!r}")
            return result

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _fail_if_broken(self) -> None:
        if self._broken_reason is not None:
            raise McpError(
                f"MCP connection is broken: {self._broken_reason}"
            )

    def _mark_broken(self, reason: str) -> McpError:
        if self._broken_reason is None:
            self._broken_reason = reason
        return McpError(f"MCP transport failed: {self._broken_reason}")

    def _send(self, payload: dict[str, Any]) -> None:
        proc = self._require_proc()
        self._fail_if_broken()
        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise self._mark_broken(
                f"failed to send to the MCP server: {exc}"
            ) from exc

    def _read_message(self) -> dict[str, Any]:
        self._require_proc()
        self._fail_if_broken()
        while True:
            try:
                line = self._inbox.get(timeout=self.request_timeout_s)
            except queue.Empty:
                raise self._mark_broken(
                    f"timed out after {self.request_timeout_s}s waiting "
                    "for the MCP server to respond"
                ) from None
            if line is None:
                raise self._mark_broken("MCP server closed the connection")
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate stray non-JSON output on stdout
            if isinstance(message, dict):
                return message

    def _require_proc(self) -> subprocess.Popen:
        if self._proc is None:
            raise McpError("client not started; call start() first")
        return self._proc


def register_mcp_tools(
    registry: ToolRegistry,
    client: McpStdioClient,
    prefix: str = "",
) -> list[str]:
    """Discover the server's tools and register them in ``registry``.

    Returns the registered (possibly prefixed) tool names. Each tool's
    server-provided ``inputSchema`` becomes the runtime's validation
    schema unchanged.
    """
    registered: list[str] = []
    for spec in client.list_tools():
        server_name = spec["name"]
        local_name = f"{prefix}{server_name}"

        def make_func(bound_client: McpStdioClient, bound_name: str):
            def call(**arguments: Any) -> str:
                return bound_client.call_tool(bound_name, arguments)

            return call

        registry.register_tool(
            Tool(
                name=local_name,
                description=spec.get("description", server_name),
                parameters=spec.get(
                    "inputSchema", {"type": "object", "properties": {}}
                ),
                func=make_func(client, server_name),
            )
        )
        registered.append(local_name)
    return registered


__all__ = ["McpError", "McpStdioClient", "register_mcp_tools"]
