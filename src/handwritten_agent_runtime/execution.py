"""Tool execution: approval gate, per-call timeouts, batches of calls.

:class:`ToolExecutor` owns everything that happens between "the model
asked for these tool calls" and "here are the tool messages": the
approval gate, argument validation, running each call on a daemon
thread with a timeout, refusing identical retries of abandoned calls,
serializing the result and truncating it. Every failure becomes a tool
message with ``is_error=True``; nothing a tool does is allowed to
escape into the agent loop.
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from .messages import Message, ToolCall
from .registry import Tool, ToolRegistry
from .trace import RunEvent, TraceEvent

ApprovalCallback = Callable[[ToolCall], bool]

TOOL_CONCURRENCY = ("read_only", "all", "none")


class _ToolWorker:
    """One tool call running on its own daemon thread.

    Python threads cannot be cancelled, so the runtime keeps a handle on
    the worker to report what eventually happened to it.
    """

    def __init__(self, tool: Tool, arguments: dict[str, Any]) -> None:
        self.tool = tool
        self.arguments = arguments
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.value = self.tool.func(**self.arguments)
        except BaseException as exc:  # reported, never re-raised here
            self.error = exc
        finally:
            self.done.set()

    def status(self) -> str:
        if not self.done.is_set():
            return "is still running"
        if self.error is not None:
            return (
                "finished late with an error "
                f"({type(self.error).__name__}: {self.error})"
            )
        text = self.value if isinstance(self.value, str) else repr(self.value)
        return f"finished late; its result was: {text[:200]}"


class _ToolTimeout(Exception):
    def __init__(self, call: _ToolWorker, timeout_s: float) -> None:
        super().__init__(f"timed out after {timeout_s}s")
        self.call = call
        self.timeout_s = timeout_s


def _call_key(name: str, arguments: dict[str, Any]) -> str:
    return name + ":" + json.dumps(arguments, sort_keys=True, default=str)


USAGE_COUNTERS = ("model_calls", "prompt_tokens_est", "completion_tokens_est")


def check_reported_usage(usage: Any) -> dict[str, int]:
    """Validate usage a tool reports (``trace_data["usage"]`` or an
    exception's ``.usage``) before it is added to the run's budget.

    Only the three counters are taken; each must be a non-negative
    ``int`` (``bool`` excluded) when present. Anything else raises
    ``ValueError``, so a buggy or hostile tool can neither crash the
    loop nor subtract from the budget.
    """
    if not isinstance(usage, dict):
        raise ValueError(f"usage must be an object, got {type(usage).__name__}")
    clean: dict[str, int] = {}
    for key in USAGE_COUNTERS:
        if key not in usage:
            continue
        value = usage[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"usage {key} must be a non-negative integer, got {value!r}")
        clean[key] = value
    return clean


def _render_result(value: Any) -> tuple[str, dict[str, Any]]:
    """A tool's return value as tool-message text plus extra span data.

    A tool may return ``{"content": ..., "trace_data": {...}}`` to
    attach metadata to its trace span. A ``"usage"`` entry in
    ``trace_data`` (a :class:`~handwritten_agent_runtime.runtime.Usage`
    dict) is also added to the parent run's usage, after
    :func:`check_reported_usage`: sub-agent delegation reports the
    child's model calls and tokens this way, so they count against the
    parent's budget. Any other value is used
    as-is when it is a string and JSON-serialized otherwise. Raises
    ``TypeError``/``ValueError`` for values that cannot be serialized.
    """
    extra: dict[str, Any] = {}
    if (
        isinstance(value, dict)
        and "content" in value
        and set(value) <= {"content", "trace_data"}
    ):
        trace_data = value.get("trace_data") or {}
        if not isinstance(trace_data, dict):
            raise TypeError(
                f"trace_data must be a dict, got {type(trace_data).__name__}"
            )
        extra = dict(trace_data)
        value = value["content"]
    if isinstance(value, str):
        return value, extra
    try:
        return json.dumps(value, ensure_ascii=False), extra
    except (TypeError, ValueError) as exc:
        raise TypeError(f"the result is not JSON-serializable ({exc})") from exc


class ToolExecutor:
    """Runs one model turn's tool calls and turns them into tool messages.

    One executor lives as long as its :class:`~handwritten_agent_runtime.runtime.Agent`:
    the record of abandoned (timed-out) calls is per agent instance.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tool_timeout_s: float,
        approval_callback: ApprovalCallback | None,
        max_tool_result_chars: int,
        tool_concurrency: str = "read_only",
    ) -> None:
        if tool_concurrency not in TOOL_CONCURRENCY:
            raise ValueError(
                f"tool_concurrency must be one of {TOOL_CONCURRENCY}, "
                f"got {tool_concurrency!r}"
            )
        self.registry = registry
        self.tool_concurrency = tool_concurrency
        self.tool_timeout_s = tool_timeout_s
        self.approval_callback = approval_callback
        self.max_tool_result_chars = max_tool_result_chars
        self._durations: dict[tuple[int, str], float] = {}
        # Usage reported by tools that run models (sub-agent delegation).
        self._usage: dict[tuple[int, str], dict[str, Any]] = {}
        # Timed-out calls to non-read-only tools, by (tool, arguments).
        self._abandoned: dict[str, _ToolWorker] = {}
        self._abandoned_lock = threading.Lock()

    def run_calls(
        self,
        calls: list[ToolCall],
        step: int,
        trace: list[TraceEvent],
        decisions: dict[str, bool] | None = None,
    ) -> Iterator[tuple[RunEvent, Message | None]]:
        """Execute one turn's tool calls.

        Concurrency follows ``tool_concurrency``: with "read_only" (the
        default) consecutive calls to ``read_only`` tools run
        concurrently, and every other call runs alone, in request order.
        "all" runs the whole turn concurrently; "none" runs it strictly
        one call at a time. A call that times out is abandoned, not
        stopped, so while a timed-out call to a tool that is not
        read-only is still running, every new call to such a tool is
        refused (in this turn and later ones). With "read_only" or
        "none", two calls to tools that are not read-only therefore
        never run at the same time; reads may still overlap an
        abandoned write.

        Yields ``(event, message_or_None)`` pairs: progress events first
        (in request order), then one event per finished call together with
        its tool message, also in request order. A finished call's event
        carries ``data["usage"]`` when the tool reported model usage.
        ``decisions`` (used when resuming a checkpoint) supplies
        out-of-band approval verdicts, keyed by call id.
        """
        outcomes: dict[int, Message] = {}
        runnable: list[tuple[int, ToolCall]] = []

        for idx, call in enumerate(calls):
            trace.append(
                TraceEvent(
                    "tool_call",
                    f"step {step}: {call.name}({json.dumps(call.arguments, ensure_ascii=False)})",
                    {"tool": call.name, "arguments": call.arguments},
                    step=step,
                    name=call.name,
                )
            )
            yield (
                RunEvent(
                    "tool_started",
                    step=step,
                    name=call.name,
                    detail=json.dumps(call.arguments, ensure_ascii=False),
                ),
                None,
            )
            tool = self.registry.get(call.name)
            explicit = None if decisions is None else decisions.get(call.id)
            gated = tool is not None and tool.approval_required
            # An explicit False is honoured for every call, gated or not.
            if gated or (explicit is not None and not explicit):
                yield from self._approval_gate(
                    idx, call, step, trace, outcomes, decisions=decisions
                )
                if idx in outcomes:
                    continue
            runnable.append((idx, call))

        for group in self._groups(runnable):
            if len(group) == 1:
                idx, call = group[0]
                outcomes[idx] = self._execute(call, step, trace)
                continue
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(group)
            ) as pool:
                futures = {
                    idx: pool.submit(self._execute, call, step, trace)
                    for idx, call in group
                }
                for idx, _call in group:
                    outcomes[idx] = futures[idx].result()

        for idx, call in enumerate(calls):
            msg = outcomes[idx]
            span = self._durations.pop((step, call.id), None)
            usage = self._usage.pop((step, call.id), None)
            yield (
                RunEvent(
                    "tool_failed" if msg.is_error else "tool_finished",
                    step=step,
                    name=call.name,
                    detail=msg.content[:200],
                    data={"usage": usage} if usage else {},
                    duration_ms=span,
                ),
                msg,
            )

    def _groups(
        self, runnable: list[tuple[int, ToolCall]]
    ) -> list[list[tuple[int, ToolCall]]]:
        """Split a turn into groups that may run concurrently."""
        if self.tool_concurrency == "all":
            return [runnable] if runnable else []
        if self.tool_concurrency == "none":
            return [[item] for item in runnable]
        groups: list[list[tuple[int, ToolCall]]] = []
        previous_shared = False  # may the last group take more calls?
        for item in runnable:
            tool = self.registry.get(item[1].name)
            # an unknown tool fails without running anything
            shared = tool is None or tool.read_only
            if shared and previous_shared:
                groups[-1].append(item)
            else:
                groups.append([item])
            previous_shared = shared
        return groups

    def _approval_gate(
        self,
        idx: int,
        call: ToolCall,
        step: int,
        trace: list[TraceEvent],
        outcomes: dict[int, Message],
        decisions: dict[str, bool] | None = None,
    ) -> Iterator[tuple[RunEvent, Message | None]]:
        yield (
            RunEvent(
                "approval_requested",
                step=step,
                name=call.name,
                detail=f"approval required for {call.name}",
                data={"arguments": call.arguments},
            ),
            None,
        )
        approved: bool | None = None
        if decisions is not None and call.id in decisions:
            approved = bool(decisions[call.id])
        if approved is None and self.approval_callback is not None:
            try:
                approved = bool(self.approval_callback(call))
            except Exception:
                approved = False
        if approved is None:
            approved = False
        trace.append(
            TraceEvent(
                "approval",
                f"step {step}: {call.name} approval "
                f"{'granted' if approved else 'denied'}",
                {"tool": call.name, "approved": approved},
                step=step,
                name=call.name,
                status="ok" if approved else "error",
            )
        )
        if not approved:
            tool = self.registry.get(call.name)
            if tool is not None and tool.approval_required:
                text = (
                    f"error: tool {call.name} requires approval and it was "
                    "denied; the tool was not executed"
                )
            else:
                text = (
                    f"error: this call to {call.name} was denied by the "
                    "approver; the tool was not executed"
                )
            trace.append(
                TraceEvent(
                    "tool_error",
                    f"{call.name}: {text}",
                    {"tool": call.name},
                    step=step,
                    name=call.name,
                    status="error",
                )
            )
            outcomes[idx] = Message(
                role="tool", content=text, tool_call_id=call.id, is_error=True
            )
            yield (
                RunEvent(
                    "approval_denied", step=step, name=call.name, detail=text
                ),
                None,
            )

    def _execute(self, call: ToolCall, step: int, trace: list[TraceEvent]) -> Message:
        """Run one tool call; every failure becomes an error tool message."""
        started = time.perf_counter()

        def finish(msg: Message) -> Message:
            self._durations[(step, call.id)] = round(
                (time.perf_counter() - started) * 1000, 2
            )
            return msg

        def fail(text: str) -> Message:
            trace.append(
                TraceEvent(
                    "tool_error",
                    f"{call.name}: {text}",
                    {"tool": call.name},
                    step=step,
                    name=call.name,
                    status="error",
                )
            )
            return finish(
                Message(role="tool", content=text, tool_call_id=call.id, is_error=True)
            )

        tool = self.registry.get(call.name)
        if tool is None:
            return fail(
                f"error: unknown tool {call.name!r}. "
                f"Available tools: {', '.join(self.registry.names())}"
            )

        try:
            error = tool.validate(call.arguments)
        except Exception as exc:  # a broken validator is a tool bug too
            return fail(
                f"error: could not validate arguments for {call.name}: "
                f"{type(exc).__name__}: {exc}"
            )
        if error is not None:
            return fail(f"error: invalid arguments for {call.name}: {error}")

        key = _call_key(call.name, call.arguments)
        if not tool.read_only:
            with self._abandoned_lock:
                earlier = self._abandoned.get(key)
            if earlier is not None:
                return fail(
                    f"error: not executed. An identical call to {call.name} "
                    "timed out earlier and was not cancelled; it "
                    f"{earlier.status()}. Running it again could repeat "
                    "its side effects, so identical retries of a timed-out "
                    "call to a tool that is not read-only are refused. "
                    "Check the outcome another way or report it."
                )

        if not tool.read_only:
            running = self._abandoned_writes_running()
            if running:
                return fail(
                    f"error: not executed. An earlier call to {running} timed "
                    "out and is still running; it was not cancelled. Starting "
                    f"{call.name}, which is not read-only, now could overlap "
                    "it, so calls to tools that are not read-only are refused "
                    "until it finishes. Report this or try again later."
                )

        try:
            worker = self._call_with_timeout(tool, call.arguments)
        except _ToolTimeout as timeout:
            if not tool.read_only:
                with self._abandoned_lock:
                    self._abandoned[key] = timeout.call
            retry_note = (
                "" if tool.read_only
                else " An identical retry of this call will be refused."
            )
            return fail(
                f"error: tool {call.name} timed out after "
                f"{timeout.timeout_s}s. The call was not cancelled: it may "
                "still be running, and its side effects may still happen."
                + retry_note
            )
        if worker.error is not None:
            # Any BaseException, SystemExit and KeyboardInterrupt
            # included: it was raised by the tool on its own thread and
            # is the tool's failure, not a request to stop the host.
            raised = worker.error
            note = ""
            reported = getattr(raised, "usage", None)
            if reported is not None:
                try:
                    self._record_usage(step, call.id, reported)
                except ValueError as exc:
                    note = f" (its reported usage was ignored: {exc})"
            return fail(
                f"error: tool {call.name} raised {type(raised).__name__}: {raised}"
                + note
            )

        try:
            content, extra_span_data = _render_result(worker.value)
        except Exception as exc:
            return fail(
                f"error: tool {call.name} ran, but its result could not be "
                f"used: {exc}. Tools must return a string or "
                "JSON-serializable data."
            )
        if "usage" in extra_span_data:
            try:
                self._record_usage(step, call.id, extra_span_data["usage"])
            except ValueError as exc:
                return fail(
                    f"error: tool {call.name} ran, but reported invalid "
                    f"usage ({exc}); its result was discarded."
                )

        truncated = False
        if len(content) > self.max_tool_result_chars:
            original_len = len(content)
            content = (
                content[: self.max_tool_result_chars]
                + f"\n... [truncated: tool result was {original_len} chars, "
                f"limit is {self.max_tool_result_chars}]"
            )
            truncated = True

        trace.append(
            TraceEvent(
                "tool_result",
                f"{call.name} -> {content[:200]}",
                {"tool": call.name, "truncated": truncated, **extra_span_data},
                step=step,
                name=call.name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        )
        return finish(Message(role="tool", content=content, tool_call_id=call.id))

    def _abandoned_writes_running(self) -> str | None:
        """Name of a timed-out, not-read-only call still running, if any."""
        with self._abandoned_lock:
            for worker in self._abandoned.values():
                if not worker.done.is_set():
                    return worker.tool.name
        return None

    def _record_usage(self, step: int, call_id: str, usage: Any) -> None:
        """Keep validated usage for the finished event; ``ValueError``
        if it is malformed (see :func:`check_reported_usage`)."""
        clean = check_reported_usage(usage)
        if clean:
            self._usage[(step, call_id)] = clean

    def _call_with_timeout(
        self, tool: Tool, arguments: dict[str, Any]
    ) -> _ToolWorker:
        """Run ``tool`` on a daemon thread and wait up to its timeout.

        A daemon thread rather than a ThreadPoolExecutor worker:
        executor workers are joined at interpreter exit, so one stuck
        call would keep the whole process alive. On timeout the thread
        is abandoned — not cancelled; Python has no way to do that —
        and :class:`_ToolTimeout` carries its handle so the caller can
        report it and refuse identical retries. A finished call is
        returned as its worker; nothing the tool raised is re-raised.
        """
        timeout = tool.timeout_s if tool.timeout_s is not None else self.tool_timeout_s
        call = _ToolWorker(tool, arguments)
        worker = threading.Thread(
            target=call.run, name=f"tool-{tool.name}", daemon=True
        )
        worker.start()
        if not call.done.wait(timeout):
            raise _ToolTimeout(call, timeout)
        return call


__all__ = ["ApprovalCallback", "ToolExecutor"]
