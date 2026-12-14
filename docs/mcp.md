# MCP client

`src/handwritten_agent_runtime/mcp_client.py`:
`initialize -> notifications/initialized -> tools/list -> tools/call`
over newline-delimited JSON-RPC 2.0 on stdio, without an MCP SDK.

## A server is untrusted input

`register_mcp_tools` defaults are defensive:

- tools are namespaced as `<serverInfo.name>__<tool>` (`prefix=""` opts
  out);
- a name that collides with an existing tool raises and registers
  nothing, so a server cannot replace e.g. the jailed, approval-gated
  `write_file`;
- every MCP tool is `approval_required` unless the caller passes
  `approval_required=False` or lists it in `trusted_tools`. Server hints
  such as `readOnlyHint` are not used to relax this;
- each `inputSchema` is checked at registration; a malformed one (not
  an object, `properties` not an object, ...) raises `McpError` and
  registers nothing, instead of crashing later inside a run. Argument
  validation honours `additionalProperties` and boolean subschemas;
- tool descriptions are passed to the model as they are: they are
  untrusted text.

## Protocol

A line with a `method` is the server's own request or notification,
never a response, even when its id equals one of ours. `ping` is
answered; any other server request gets error -32601 (no sampling,
roots or elicitation). The server must answer the handshake with the
protocol version the client sent (`2024-11-05`), otherwise the client
disconnects. Lines longer than `max_message_chars` (default 4 MiB) are
not read into memory; they break the connection.

## Failure behaviour

A server that dies, hangs or never starts surfaces as `McpError`, which
the runtime turns into an error tool message. Reads go through a daemon
reader thread and a queue with **one deadline per request**
(`request_timeout_s`, default 30s) measured from when the request was
sent; notifications and unrelated lines do not extend it. After EOF, a
timeout or a broken pipe the client is *broken* and later requests fail
immediately. Calls to one server are serialized (one stdio pipe).

Limit: writes to the server's stdin are not time-bounded, so a server
that stops reading while it is sent more than a pipe buffer's worth of
data could still block a call.

Tests: `tests/test_mcp_safety.py`, `tests/test_mcp_resilience.py`,
`tests/test_mcp_hostile.py` (a fixture server with malformed schemas,
pings, unknown requests, a wrong protocol version, an oversized line
and injected text).
