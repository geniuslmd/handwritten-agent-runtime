"""A hand-written MCP client bridge (JSON-RPC over stdio).

Implements just enough of the Model Context Protocol by hand — no MCP
SDK — to use tools from an external MCP server inside this runtime:

    initialize -> notifications/initialized -> tools/list -> tools/call

Messages are newline-delimited JSON-RPC 2.0, as MCP's stdio transport
specifies. The conversation runs both ways: a line with a ``method``
is the server's own request or notification, never a response, even
when its id equals one of ours. ``ping`` is answered; any other server
request gets JSON-RPC error -32601 (this client offers no sampling,
roots or elicitation). The server must answer the handshake with the
protocol version this client sent (``2024-11-05``); otherwise the
client disconnects. Lines longer than ``max_message_chars`` are not
read into memory: they break the connection. Discovered tools are registered into a
:class:`~handwritten_agent_runtime.runtime.ToolRegistry` with their
server-provided ``inputSchema``; calls are serialized with a lock,
because one stdio pipe is a single conversation.

A server's tool list is untrusted input, so registration is
defensive by default (see :func:`register_mcp_tools`): tools are
namespaced by server name, a name collision with an existing tool is
refused rather than replacing it, and every discovered tool requires
approval unless the caller explicitly trusts it. Server-supplied
hints such as ``readOnlyHint`` are not used to relax any of this.

Failure behaviour is deliberate: a server that dies mid-session, hangs
without answering, or cannot be started at all surfaces as
:class:`McpError` — never as a hang and never as a bare
``BrokenPipeError`` escaping into the agent loop (the runtime turns it
into an error tool message, like any other tool failure). Reads run
through a daemon reader thread feeding a queue, so every request has
a real timeout: one deadline per request, ``request_timeout_s`` after
the request was sent. Notifications, responses to other ids and stray
output do not extend it — a server that chatters progress
notifications but never answers still times out on schedule.
``call_tool`` additionally waits at most ``request_timeout_s`` for the
pipe lock held by a concurrent call. Once the transport breaks (EOF,
timeout, broken pipe) the client is *broken*: later requests fail
immediately with the recorded reason instead of blocking again on a
dead pipe (after a timeout the late response could otherwise be read
as the answer to the next request).
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import time
from collections.abc import Iterable
from typing import Any

from .runtime import Tool, ToolRegistry

PROTOCOL_VERSION = "2024-11-05"
# JSON-RPC "Method not found", sent for server requests we do not serve.
METHOD_NOT_FOUND = -32601


class _ReaderStopped:
    """Queue marker: the reader thread stopped, for ``reason``."""

    def __init__(self, reason: str) -> None:
        self.reason = reason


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
        max_message_chars: int = 4 * 1024 * 1024,
    ) -> None:
        if not command:
            raise ValueError("command must not be empty")
        if request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be > 0")
        if max_message_chars < 1:
            raise ValueError("max_message_chars must be >= 1")
        self.command = command
        self.client_name = client_name
        self.client_version = client_version
        self.request_timeout_s = request_timeout_s
        self.max_message_chars = max_message_chars
        self._proc: subprocess.Popen | None = None
        self._next_id = 0
        self._lock = threading.Lock()
        self._inbox: queue.Queue[str | _ReaderStopped] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._broken_reason: str | None = None
        # serverInfo from the initialize handshake ({} until started)
        self.server_info: dict[str, Any] = {}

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
        version = result.get("protocolVersion")
        if version != PROTOCOL_VERSION:
            # The server picked a version this client does not speak;
            # the spec says to disconnect rather than guess.
            self.close()
            raise McpError(
                f"MCP server answered protocol version {version!r}; this "
                f"client implements {PROTOCOL_VERSION!r} only"
            )
        self._notify("notifications/initialized", {})
        info = result.get("serverInfo")
        self.server_info = dict(info) if isinstance(info, dict) else {}
        return result

    def _pump(self) -> None:
        """Reader thread: move stdout lines into the inbox queue.

        Lines are read with a cap of ``max_message_chars``: a longer
        line is never held in memory whole. It stops the reader, and
        the waiting request fails. On EOF or a read failure the reader
        also stops, so a waiting request fails instead of blocking
        forever on a dead server.
        """
        proc = self._proc
        reason = "MCP server closed the connection"
        try:
            assert proc is not None and proc.stdout is not None
            limit = self.max_message_chars
            while True:
                line = proc.stdout.readline(limit + 1)
                if not line:
                    break
                if len(line) > limit and not (
                    len(line) == limit + 1 and line.endswith("\n")
                ):
                    reason = (
                        "MCP server sent a message larger than "
                        f"{limit} characters"
                    )
                    break
                self._inbox.put(line)
        except Exception as exc:
            reason = f"reading from the MCP server failed: {exc}"
        finally:
            self._inbox.put(_ReaderStopped(reason))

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

    def __enter__(self) -> McpStdioClient:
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
        # one stdio pipe = one conversation at a time
        if not self._lock.acquire(timeout=self.request_timeout_s):
            raise McpError(
                f"MCP tools/call {name}: timed out after "
                f"{self.request_timeout_s}s waiting for another call on "
                "the same server to finish"
            )
        try:
            result = self._request(
                "tools/call", {"name": name, "arguments": arguments}
            )
        finally:
            self._lock.release()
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
        # One deadline for the whole request, fixed at send time: lines
        # that are not our response must not restart the clock.
        deadline = time.monotonic() + self.request_timeout_s
        while True:
            message = self._read_message(deadline)
            if "method" in message:
                # The server's own request or notification, not a
                # response: its id lives in the server's id space and
                # may equal ours.
                self._handle_server_message(message)
                continue
            if message.get("id") != request_id:
                continue  # a response to some other (timed-out) request
            if "error" in message:
                error = message["error"]
                raise McpError(
                    f"MCP {method} failed: {error.get('message', error)}"
                )
            result = message.get("result")
            if not isinstance(result, dict):
                raise McpError(f"MCP {method}: unexpected result {result!r}")
            return result

    def _handle_server_message(self, message: dict[str, Any]) -> None:
        """Answer a server-to-client request; ignore notifications.

        ``ping`` gets an empty result, as the spec requires. This client
        offers no other capabilities (no sampling, roots or elicitation),
        so every other request gets JSON-RPC error -32601.
        """
        if "id" not in message:
            return  # notification: nothing to answer
        if message.get("method") == "ping":
            self._send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
            return
        self._send(
            {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {
                    "code": METHOD_NOT_FOUND,
                    "message": f"Method not found: {message.get('method')}",
                },
            }
        )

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

    def _read_message(self, deadline: float) -> dict[str, Any]:
        """Next JSON object from the server, or McpError at ``deadline``
        (a ``time.monotonic()`` value)."""
        self._require_proc()
        self._fail_if_broken()
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise queue.Empty
                line = self._inbox.get(timeout=remaining)
            except queue.Empty:
                raise self._mark_broken(
                    f"timed out after {self.request_timeout_s}s waiting "
                    "for the MCP server to respond"
                ) from None
            if isinstance(line, _ReaderStopped):
                raise self._mark_broken(line.reason)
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


_NAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def default_prefix(client: McpStdioClient) -> str:
    """The default tool-name namespace for ``client``: ``"<server>__"``.

    ``<server>`` is the ``serverInfo.name`` from the handshake with any
    character outside ``[A-Za-z0-9_-]`` replaced by ``_`` (function-
    calling APIs restrict tool names to that alphabet), or ``"mcp"``
    when the server did not name itself.
    """
    raw = str(client.server_info.get("name") or "").strip()
    name = _NAME_UNSAFE_RE.sub("_", raw).strip("_") or "mcp"
    return f"{name}__"


def register_mcp_tools(
    registry: ToolRegistry,
    client: McpStdioClient,
    prefix: str | None = None,
    *,
    approval_required: bool = True,
    trusted_tools: Iterable[str] = (),
) -> list[str]:
    """Discover the server's tools and register them in ``registry``.

    Returns the registered (prefixed) tool names. Each tool's
    server-provided ``inputSchema`` becomes the runtime's validation
    schema unchanged, after a shape check
    (:func:`~handwritten_agent_runtime.registry.check_parameters_schema`):
    a malformed schema raises :class:`McpError` and nothing from this
    server is registered. Descriptions are passed to the model as-is;
    they are untrusted text (prompt injection is possible), which is
    one more reason the approval gate is on by default.

    Safe defaults, because the tool list comes from another process:

    - ``prefix`` defaults to :func:`default_prefix` (``"<server>__"``),
      so ``write_file`` from a server named ``files`` is registered as
      ``files__write_file``. Pass ``prefix=""`` to opt out of
      namespacing.
    - A name that collides with an already-registered tool raises
      ``ValueError`` and nothing from this server is registered (the
      check runs before the first registration). An MCP server can
      never replace a local tool, whatever the prefix.
    - Every discovered tool is ``approval_required`` unless
      ``approval_required=False`` is passed, or its *server-side* name
      is listed in ``trusted_tools``. Naming a tool in
      ``trusted_tools`` that the server does not advertise raises
      ``ValueError`` (a typo there would otherwise silently keep the
      gate on — or, worse, hide that the server changed its tools).
    """
    if prefix is None:
        prefix = default_prefix(client)
    trusted = set(trusted_tools)
    specs = client.list_tools()
    advertised = {str(spec.get("name", "")) for spec in specs}
    unknown = sorted(trusted - advertised)
    if unknown:
        raise ValueError(
            f"trusted_tools names not advertised by the server: {unknown}"
        )

    planned: list[Tool] = []
    seen: set[str] = set()
    for spec in specs:
        server_name = spec.get("name")
        if not isinstance(server_name, str) or not server_name:
            raise McpError(f"MCP server advertised a tool without a name: {spec!r}")
        local_name = f"{prefix}{server_name}"
        if registry.get(local_name) is not None or local_name in seen:
            raise ValueError(
                f"MCP tool {server_name!r} would be registered as "
                f"{local_name!r}, which is already registered; refusing "
                "to replace it (use a different prefix)"
            )
        seen.add(local_name)

        def make_func(bound_client: McpStdioClient, bound_name: str):
            def call(**arguments: Any) -> str:
                return bound_client.call_tool(bound_name, arguments)

            return call

        try:
            tool = Tool(
                name=local_name,
                description=str(spec.get("description") or server_name),
                parameters=spec.get(
                    "inputSchema", {"type": "object", "properties": {}}
                ),
                func=make_func(client, server_name),
                approval_required=approval_required
                and server_name not in trusted,
            )
        except ValueError as exc:
            raise McpError(
                f"MCP tool {server_name!r} has an invalid inputSchema: {exc}"
            ) from exc
        planned.append(tool)
    for tool in planned:
        registry.register_tool(tool)
    return [tool.name for tool in planned]


__all__ = ["McpError", "McpStdioClient", "default_prefix", "register_mcp_tools"]
