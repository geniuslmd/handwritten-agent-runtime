"""Hand-written minimal agent runtime (standard library only).

The agent loop is the classic ReAct skeleton written out by hand:

    model -> (tool_calls?) -> validate -> execute -> tool messages -> model -> ...

On top of that skeleton this runtime adds the pieces that current
(2025-2026) agent frameworks treat as standard, each implemented from
scratch with the standard library only:

- **Parallel tool calls** — several tool calls from one model turn run
  concurrently; results come back in request order.
- **Event stream** — ``run_events()`` yields structured events as the run
  progresses; ``run()`` is built on top of it.
- **Approval hook (human-in-the-loop)** — tools marked
  ``approval_required`` need an approval callback's consent before they
  execute; the default is *deny*.
- **Context policy** — a pluggable hook shapes what the model sees on
  each call; the bundled policy keeps the system prompt, the task and a
  contiguous recent tail (tool calls stay with their results) when an
  estimated token budget is exceeded. The run's own history is never
  trimmed.
- **Guardrails** — oversized tool results are truncated with a marker;
  transient model errors are retried with bounded backoff.
- **Structured trace** — every step is recorded with timing and status,
  and the whole trace exports to JSON spans.
- **Checkpointing** — with ``checkpoint_path`` set, a run that pauses for
  an approval decision (``awaiting_approval``) or exhausts its step
  budget (``max_steps``) writes its full state (messages, trace, pending
  tool calls) to a JSON file; :meth:`Agent.resume` continues it later,
  possibly in a fresh process.
- **Structured output** — ``run(..., output_schema=...)`` validates the
  model's final answer as JSON against a hand-rolled schema-lite (see
  :mod:`handwritten_agent_runtime.validation`); failures are fed back for a bounded number of
  retries, then the run stops as ``output_validation_failed``. Schema
  fields may use a *dynamic enum* (``enum_from`` + ``enum_bindings``):
  the allowed values are computed from this run's tool results, so a
  field can only take values a tool actually returned.
- **Grounding check** — ``run(..., grounding="warn" | "retry")``
  extracts the verifiable claims of the final answer (rail-line names
  in Japanese and English, unit-anchored numbers) and checks each
  against the run's tool results (see :mod:`handwritten_agent_runtime.grounding`). ``warn``
  records a :class:`~handwritten_agent_runtime.grounding.GroundingReport` in the trace and
  on the result; ``retry`` additionally feeds the ungrounded claims
  back and lets the model rewrite its answer once.
- **Coverage check** — grounding's recall twin. ``run(...,
  required_points=...)`` names the points a complete answer must
  cover (a list, or a callable deriving them from the tool results);
  the final answer is checked for omissions, and in ``retry`` mode
  the missing points are fed back together with the ungrounded
  claims. Grounding alone can be gamed by deleting items; coverage
  is what catches the deletion.
- **Usage accounting + budget** — every run accumulates a
  :class:`Usage` (model calls, *estimated* prompt/completion tokens,
  wall clock). ``run(..., max_tokens_est=N)`` stops the run with
  ``budget_exceeded`` — checkpointed like ``max_steps`` — once the
  running estimate crosses N before a model call. ``max_duration_s``
  is the wall-clock counterpart, checked at the same point.

Design rules that have not changed:

- No framework imports. Standard library only.
- Tool failures never crash the loop. Validation errors, exceptions,
  timeouts and approval denials are returned to the model as tool
  messages with ``is_error=True`` so the model can react.
- Timeouts are reported honestly. A Python thread cannot be killed, so
  a tool call that exceeds its timeout is *abandoned, not cancelled*:
  it keeps running on a daemon thread (which does not keep the
  interpreter alive at exit) and its side effects may still happen.
  The model is told exactly that, and an identical retry of a
  timed-out call to a tool that is not ``read_only`` is refused for
  the lifetime of the :class:`Agent`, so a retry cannot repeat the
  side effect.
- The loop ends in a documented stopped state, never an exception:
  ``final_answer``, ``max_steps``, ``model_error`` (the model kept
  failing after the bounded retries), ``awaiting_approval`` (only in
  checkpoint mode, see :class:`Agent`), ``output_validation_failed``
  (only when an output schema was given), or ``budget_exceeded``
  (only when a token or wall-clock budget was given).
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Iterator,
    Optional,
    Protocol,
    get_type_hints,
    runtime_checkable,
)

from .grounding import (
    AnswerQualityReport,
    CoverageReport,
    GroundingConfig,
    GroundingReport,
    check_coverage,
    check_grounding,
    tool_corpus,
    tool_evidence,
)
from .validation import EnumExtractor, resolve_enum_bindings, validate_output

# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------

ROLES = ("system", "user", "assistant", "tool")


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """A single conversation message.

    ``role == "tool"`` messages carry the result of a ToolCall back to the
    model; ``tool_call_id`` links them. ``is_error`` marks results that are
    actually failures (validation, exception, timeout, denial) so callers
    and models can tell them apart from successful output.
    """

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    is_error: bool = False

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "name": c.name, "arguments": c.arguments}
                for c in self.tool_calls
            ]
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.is_error:
            d["is_error"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        """Inverse of :meth:`to_dict` (used when loading a checkpoint)."""
        calls = [
            ToolCall(
                id=c["id"],
                name=c["name"],
                arguments=c.get("arguments", {}),
            )
            for c in data.get("tool_calls", [])
        ]
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            is_error=bool(data.get("is_error", False)),
        )


# --------------------------------------------------------------------------
# Model protocol
# --------------------------------------------------------------------------


@dataclass
class ModelResponse:
    """What a model returns from one completion."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class Model(Protocol):
    """Anything that can complete a conversation, optionally calling tools."""

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        ...


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

_TYPE_MAP: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python type hint to a small JSON-schema-style fragment."""
    if annotation in _TYPE_MAP:
        return {"type": _TYPE_MAP[annotation]}
    origin = getattr(annotation, "__origin__", None)
    if origin is list:
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    args = [a for a in getattr(annotation, "__args__", ()) if a is not type(None)]
    if len(args) == 1 and args[0] in _TYPE_MAP:
        return {"type": _TYPE_MAP[args[0]]}
    return {"type": "string"}


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


@dataclass
class Tool:
    """A registered tool: callable plus its spec.

    ``approval_required`` tools are not executed until the agent's
    approval callback consents (see :class:`Agent`). ``timeout_s``
    overrides the agent's default ``tool_timeout_s`` for this tool.

    A tool function may return either a plain value (serialized as the
    tool result) or a dict of exactly ``{"content": ..., "trace_data":
    {...}}`` — then ``content`` becomes the result and ``trace_data`` is
    merged into the tool's trace span. Sub-agent delegation uses this to
    report the child's step count without polluting the result text.
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON-schema-style object schema
    func: Callable[..., Any]
    approval_required: bool = False
    read_only: bool = False
    timeout_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.timeout_s is not None and not self.timeout_s > 0:
            raise ValueError("timeout_s must be > 0 (or None for the default)")

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "read_only": self.read_only,
            "approval_required": self.approval_required,
        }

    def validate(self, arguments: dict[str, Any]) -> Optional[str]:
        """Return an error string, or None if the arguments are acceptable."""
        if not isinstance(arguments, dict):
            return "arguments must be a JSON object"
        props: dict[str, Any] = self.parameters.get("properties", {})
        for required in self.parameters.get("required", []):
            if required not in arguments:
                return f"missing required argument: {required}"
        for key, value in arguments.items():
            if key not in props:
                return f"unknown argument: {key}"
            expected = props[key].get("type")
            if expected and not _type_matches(value, expected):
                return (
                    f"argument {key!r} must be of type {expected}, "
                    f"got {type(value).__name__}"
                )
        return None


class ToolRegistry:
    """Holds tools; use :meth:`tool` as a decorator to register functions.

    Names are unique: registering a second tool under an existing name
    raises ``ValueError`` instead of silently replacing the first one.
    Silent replacement would let a later source of tools (an MCP
    server, say) swap out a jailed or approval-gated local tool for its
    own implementation without anyone noticing.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(
        self,
        func: Optional[Callable[..., Any]] = None,
        *,
        approval_required: bool = False,
        read_only: bool = False,
        timeout_s: Optional[float] = None,
    ) -> Callable[..., Any]:
        """Register a function as a tool.

        Usable bare (``@registry.tool``) or with options
        (``@registry.tool(approval_required=True)``). The JSON-schema-style
        spec is generated from the function's type hints and docstring.
        ``read_only`` marks tools that never mutate anything (a
        read/write separation hint for callers and policies; it also
        decides whether a timed-out call may be retried, see
        :class:`Agent`). ``timeout_s`` overrides the agent's default
        tool timeout for this tool.
        """

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            name = f.__name__
            doc = inspect.getdoc(f) or ""
            description = doc.strip().split("\n")[0] if doc.strip() else name
            signature = inspect.signature(f)
            try:
                hints = get_type_hints(f)
            except Exception:
                hints = {}
            properties: dict[str, Any] = {}
            required: list[str] = []
            for param_name, param in signature.parameters.items():
                if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue
                properties[param_name] = _annotation_to_schema(
                    hints.get(param_name, param.annotation)
                )
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
            parameters: dict[str, Any] = {
                "type": "object",
                "properties": properties,
            }
            if required:
                parameters["required"] = required
            self.register_tool(
                Tool(
                    name=name,
                    description=description,
                    parameters=parameters,
                    func=f,
                    approval_required=approval_required,
                    read_only=read_only,
                    timeout_s=timeout_s,
                )
            )
            return f

        if func is not None:
            return register(func)
        return register

    def register_tool(self, tool: Tool) -> Tool:
        """Register an already-built Tool (used by the MCP bridge).

        Raises ``ValueError`` if a tool with the same name exists.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"tool {tool.name!r} is already registered; refusing to "
                "replace it"
            )
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [self._tools[name].spec() for name in self.names()]


# --------------------------------------------------------------------------
# Context management
# --------------------------------------------------------------------------


@runtime_checkable
class ContextPolicy(Protocol):
    """Hook that decides what the model sees before each model call.

    It receives a copy of the full history and returns the view for the
    next model call; the agent's history itself is never replaced.
    """

    def apply(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Return ``(messages_for_the_model, dropped_count)``."""
        ...


def estimate_tokens(messages: list[Message]) -> int:
    """Rough token estimate: total characters / 4.

    This is a heuristic for budgeting, not a real tokenizer — it exists so
    the policy has *some* stable, dependency-free size signal.
    """
    chars = 0
    for m in messages:
        chars += len(m.content)
        for call in m.tool_calls:
            chars += len(call.name) + len(json.dumps(call.arguments))
    return (chars + 3) // 4


class TokenBudgetContextPolicy:
    """Trim old history when the conversation exceeds an estimated budget.

    The result is always a well-formed conversation:

    - System messages and the first user message (the task) are pinned
      and never dropped.
    - The rest is kept as a *contiguous* most-recent tail: walking back
      from the newest message, older messages are kept until the next
      one does not fit, and everything before that point is dropped.
      (Skipping one large message to keep older ones would leave a gap
      the model cannot see.)
    - An assistant message that requested tool calls and the tool
      results answering it form one unit, kept or dropped together, so
      no call loses its result and no result is orphaned.
    - The newest unit is always kept, even when it alone exceeds the
      budget: the model must see the latest results to make progress.
      The budget is therefore a target, not a hard limit.

    The policy only shapes what the *model* sees for one call; the
    agent's own history is not modified (see :class:`Agent`).
    """

    def __init__(self, max_estimated_tokens: int = 4000) -> None:
        if max_estimated_tokens < 1:
            raise ValueError("max_estimated_tokens must be >= 1")
        self.max_estimated_tokens = max_estimated_tokens

    def apply(self, messages: list[Message]) -> tuple[list[Message], int]:
        if estimate_tokens(messages) <= self.max_estimated_tokens:
            return messages, 0
        pinned = {i for i, m in enumerate(messages) if m.role == "system"}
        first_user = next(
            (i for i, m in enumerate(messages) if m.role == "user"), None
        )
        if first_user is not None:
            pinned.add(first_user)

        # Group the unpinned messages into units: an assistant message
        # plus the tool results that follow it, or a single message.
        units: list[list[int]] = []
        for i, m in enumerate(messages):
            if i in pinned:
                continue
            if (
                m.role == "tool"
                and units
                and messages[units[-1][0]].role == "assistant"
                and messages[units[-1][0]].tool_calls
            ):
                units[-1].append(i)
            else:
                units.append([i])

        def cost(indices: list[int]) -> int:
            return estimate_tokens([messages[i] for i in indices])

        budget_left = self.max_estimated_tokens - cost(sorted(pinned))
        kept = set(pinned)
        for n, unit in enumerate(reversed(units)):
            unit_cost = cost(unit)
            if n > 0 and unit_cost > budget_left:
                break  # contiguous tail: stop at the first misfit
            kept.update(unit)
            budget_left -= unit_cost
        result = [m for i, m in enumerate(messages) if i in kept]
        return result, len(messages) - len(result)


# --------------------------------------------------------------------------
# Trace + events
# --------------------------------------------------------------------------


@dataclass
class TraceEvent:
    kind: str  # model_call | model_retry | tool_call | tool_result |
    #            tool_error | context_trimmed | approval |
    #            output_validation | grounding_check | stop
    detail: str
    data: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    name: str = ""
    duration_ms: Optional[float] = None
    status: str = "ok"  # ok | error

    def __str__(self) -> str:
        return f"[{self.kind}] {self.detail}"

    def to_span(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "name": self.name,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "detail": self.detail,
            "data": self.data,
        }

    @classmethod
    def from_span(cls, span: dict[str, Any]) -> "TraceEvent":
        """Inverse of :meth:`to_span` (used when loading a checkpoint)."""
        return cls(
            kind=span["kind"],
            detail=span.get("detail", ""),
            data=span.get("data", {}),
            step=span.get("step", 0),
            name=span.get("name", ""),
            duration_ms=span.get("duration_ms"),
            status=span.get("status", "ok"),
        )


def trace_to_json(trace: list[TraceEvent], indent: int = 2) -> str:
    """Serialize a trace to JSON spans (step, kind, name, duration, status)."""
    return json.dumps([e.to_span() for e in trace], ensure_ascii=False, indent=indent)


@dataclass
class RunEvent:
    """One event from the streaming run API.

    ``kind`` is one of: run_started, context_trimmed, model_responded,
    model_retry, approval_requested, approval_denied, approval_pending,
    output_validation_failed, grounding_checked, tool_started,
    tool_finished, tool_failed, run_stopped. The final event
    (``run_stopped``) carries the completed :class:`RunResult` in
    ``result``.
    """

    kind: str
    step: int = 0
    name: str = ""
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: Optional[float] = None
    result: Optional["RunResult"] = None


@dataclass
class Usage:
    """Accumulated usage of one run (across resume segments).

    Token counts are *estimates* — the same characters/4 heuristic as
    :func:`estimate_tokens`, not a real tokenizer and not billing
    data. They exist for budgeting and reporting, and are labeled as
    estimates everywhere they surface.
    """

    model_calls: int = 0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    duration_ms: float = 0.0

    @property
    def total_tokens_est(self) -> int:
        return self.prompt_tokens_est + self.completion_tokens_est

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_calls": self.model_calls,
            "prompt_tokens_est": self.prompt_tokens_est,
            "completion_tokens_est": self.completion_tokens_est,
            "total_tokens_est": self.total_tokens_est,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Usage":
        return cls(
            model_calls=int(data.get("model_calls", 0)),
            prompt_tokens_est=int(data.get("prompt_tokens_est", 0)),
            completion_tokens_est=int(data.get("completion_tokens_est", 0)),
            duration_ms=float(data.get("duration_ms", 0.0)),
        )


# A coverage requirement for run(): either the required points
# themselves, or a callable computing them from the run's tool-result
# texts (e.g. "every line the station tool returned").
RequiredPoints = Any  # Iterable[str] | Callable[[list[str]], Iterable[str]]


@dataclass
class RunResult:
    answer: Optional[str]
    stop_reason: str  # "final_answer" | "max_steps" | "model_error" |
    #                   "awaiting_approval" | "output_validation_failed" |
    #                   "budget_exceeded"
    messages: list[Message]
    trace: list[TraceEvent]
    steps: int
    # Tool calls left unexecuted when the run paused for approval
    # (stop_reason == "awaiting_approval"); empty otherwise.
    pending_calls: list[ToolCall] = field(default_factory=list)
    # Last output-validation errors (stop_reason ==
    # "output_validation_failed"); empty otherwise.
    validation_errors: list[str] = field(default_factory=list)
    # The parsed JSON answer when an output_schema was given and the
    # final answer validated; None otherwise.
    output: Any = None
    # The grounding report of the final check, when the run used
    # grounding="warn"/"retry"; None when grounding was off.
    grounding_report: Optional[GroundingReport] = None
    # The coverage report of the final check, when the run was given
    # required_points; None otherwise.
    coverage_report: Optional[CoverageReport] = None
    # Accumulated usage (estimated tokens, model calls, wall clock);
    # always set for runs driven by Agent, None for hand-built results.
    usage: Optional[Usage] = None

    @property
    def stopped_by_max_steps(self) -> bool:
        return self.stop_reason == "max_steps"

    @property
    def answer_quality(self) -> AnswerQualityReport:
        """Grounding (precision) + coverage (recall) as one report."""
        return AnswerQualityReport(
            grounding=self.grounding_report, coverage=self.coverage_report
        )

    def trace_json(self, indent: int = 2) -> str:
        return trace_to_json(self.trace, indent=indent)


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

CHECKPOINT_VERSION = 1
_CHECKPOINT_STOP_REASONS = ("awaiting_approval", "max_steps", "budget_exceeded")


class CheckpointError(ValueError):
    """A checkpoint file is unreadable, malformed or inconsistent."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_call(raw: Any, where: str) -> None:
    if not isinstance(raw, dict):
        raise CheckpointError(f"{where}: expected an object")
    if not isinstance(raw.get("id"), str) or not raw["id"]:
        raise CheckpointError(f"{where}: id must be a non-empty string")
    if not isinstance(raw.get("name"), str) or not raw["name"]:
        raise CheckpointError(f"{where}: name must be a non-empty string")
    if not isinstance(raw.get("arguments", {}), dict):
        raise CheckpointError(f"{where}: arguments must be an object")


def validate_checkpoint(data: Any) -> dict[str, Any]:
    """Check a checkpoint's structure and internal consistency.

    Returns ``data`` unchanged, or raises :class:`CheckpointError`.
    Besides shapes and types, it checks that every pending call is one
    of the tool calls of the final assistant message — exactly as the
    model requested it, still unanswered — so that resuming can only
    execute what the paused run actually asked for.
    """
    if not isinstance(data, dict):
        raise CheckpointError("checkpoint must be a JSON object")
    if data.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError(
            f"unsupported checkpoint version {data.get('version')!r} "
            f"(expected {CHECKPOINT_VERSION})"
        )
    if data.get("stop_reason") not in _CHECKPOINT_STOP_REASONS:
        raise CheckpointError(
            f"unexpected stop_reason {data.get('stop_reason')!r}"
        )
    steps_used = data.get("steps_used")
    if not _is_int(steps_used) or steps_used < 0:
        raise CheckpointError("steps_used must be a non-negative integer")
    pending_step = data.get("pending_step")
    if pending_step is not None and (not _is_int(pending_step) or pending_step < 0):
        raise CheckpointError("pending_step must be a non-negative integer or null")
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise CheckpointError("messages must be a list")
    for n, raw in enumerate(messages):
        if not isinstance(raw, dict):
            raise CheckpointError(f"messages[{n}]: expected an object")
        if raw.get("role") not in ROLES:
            raise CheckpointError(f"messages[{n}]: unknown role {raw.get('role')!r}")
        if not isinstance(raw.get("content", ""), str):
            raise CheckpointError(f"messages[{n}]: content must be a string")
        calls = raw.get("tool_calls", [])
        if not isinstance(calls, list):
            raise CheckpointError(f"messages[{n}]: tool_calls must be a list")
        for k, call in enumerate(calls):
            _check_call(call, f"messages[{n}].tool_calls[{k}]")
        if raw.get("tool_call_id") is not None and not isinstance(
            raw["tool_call_id"], str
        ):
            raise CheckpointError(f"messages[{n}]: tool_call_id must be a string")
    trace = data.get("trace")
    if not isinstance(trace, list) or not all(
        isinstance(span, dict) and isinstance(span.get("kind"), str)
        for span in trace
    ):
        raise CheckpointError("trace must be a list of span objects")
    usage = data.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise CheckpointError("usage must be an object or null")
    pending = data.get("pending_calls", [])
    if not isinstance(pending, list):
        raise CheckpointError("pending_calls must be a list")
    for k, call in enumerate(pending):
        _check_call(call, f"pending_calls[{k}]")
    if pending:
        if data["stop_reason"] != "awaiting_approval":
            raise CheckpointError(
                "pending_calls present but stop_reason is not awaiting_approval"
            )
        last = messages[-1] if messages else {}
        if last.get("role") != "assistant":
            raise CheckpointError(
                "pending calls must answer the final assistant message"
            )
        requested = {
            c["id"]: (c["name"], c.get("arguments", {}))
            for c in last.get("tool_calls", [])
        }
        ids = [c["id"] for c in pending]
        if len(set(ids)) != len(ids):
            raise CheckpointError("pending call ids are not unique")
        for call in pending:
            if requested.get(call["id"]) != (call["name"], call.get("arguments", {})):
                raise CheckpointError(
                    f"pending call {call['id']!r} does not match a tool call "
                    "of the final assistant message"
                )
    return data


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read and validate a checkpoint written by a paused/exhausted run.

    Raises :class:`CheckpointError` if the file is not valid JSON or
    fails :func:`validate_checkpoint`.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    return validate_checkpoint(data)


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------

ApprovalCallback = Callable[[ToolCall], bool]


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
        self.error: Optional[BaseException] = None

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


class Agent:
    """The hand-written agent loop, with the 2025-era harness pieces.

    Approval semantics: a tool marked ``approval_required`` is executed
    only with consent. If an ``approval_callback`` is set, it decides
    synchronously (default deny on any doubt). If no callback is set
    *and* ``checkpoint_path`` is set, the run instead pauses: it stops
    with ``stop_reason == "awaiting_approval"``, writes a checkpoint, and
    waits for :meth:`resume` to supply the decisions. Without either,
    approval-required calls are denied (the v1 behaviour).

    Timeout semantics: each tool call runs on its own daemon thread and
    is awaited for the tool's ``timeout_s`` (default ``tool_timeout_s``).
    On timeout the model receives an error saying the call was *not*
    cancelled and may still be running. The call is remembered, and an
    identical call (same tool, same arguments) to a tool that is not
    ``read_only`` is refused — with whatever is known about the
    original's outcome — for the lifetime of this Agent instance.
    Daemon threads do not block interpreter exit; a call still running
    at exit is killed abruptly, mid-operation.
    """

    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        max_steps: int = 8,
        tool_timeout_s: float = 10.0,
        approval_callback: Optional[ApprovalCallback] = None,
        context_policy: Optional[ContextPolicy] = None,
        max_tool_result_chars: int = 4000,
        model_retries: int = 2,
        retry_backoff_s: float = 0.5,
        checkpoint_path: Optional[str | Path] = None,
        output_validation_retries: int = 2,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.tool_timeout_s = tool_timeout_s
        self.approval_callback = approval_callback
        self.context_policy = context_policy
        self.max_tool_result_chars = max_tool_result_chars
        self.model_retries = model_retries
        self.retry_backoff_s = retry_backoff_s
        self.checkpoint_path = (
            str(checkpoint_path) if checkpoint_path is not None else None
        )
        self.output_validation_retries = output_validation_retries
        self._pending_retry_events: list[RunEvent] = []
        self._durations: dict[tuple[int, str], float] = {}
        # Timed-out calls to non-read-only tools, by (tool, arguments).
        self._abandoned: dict[str, _ToolWorker] = {}
        self._abandoned_lock = threading.Lock()

    # -- public API --------------------------------------------------------

    def run(
        self,
        user_text: str,
        system_prompt: Optional[str] = None,
        on_event: Optional[Callable[[RunEvent], None]] = None,
        output_schema: Optional[dict[str, Any]] = None,
        grounding: str = "off",
        grounding_config: Optional[GroundingConfig] = None,
        enum_bindings: Optional[dict[str, EnumExtractor]] = None,
        required_points: RequiredPoints = None,
        max_tokens_est: Optional[int] = None,
        max_duration_s: Optional[float] = None,
    ) -> RunResult:
        """Run to completion. Built on top of :meth:`run_events`.

        ``grounding`` is "off" (default), "warn" (check the final
        answer's claims against the tool results and record the
        report) or "retry" (additionally feed ungrounded claims back
        once and let the model rewrite its answer). ``enum_bindings``
        maps dynamic-enum names in ``output_schema`` to extractor
        functions over the run's tool-result texts.
        ``required_points`` — a list of points the final answer must
        cover, or a callable deriving them from the run's tool-result
        texts — enables the coverage check (recorded whenever given;
        omissions are fed back only in grounding ``retry`` mode).
        ``max_tokens_est`` stops the run as ``budget_exceeded`` once
        the estimated token total crosses it before a model call.
        ``max_duration_s`` is a wall-clock budget for this call: once
        it has elapsed, the run stops as ``budget_exceeded`` before
        its next model call (an in-flight model or tool call is not
        interrupted).
        """
        result: Optional[RunResult] = None
        for event in self.run_events(
            user_text,
            system_prompt,
            output_schema=output_schema,
            grounding=grounding,
            grounding_config=grounding_config,
            enum_bindings=enum_bindings,
            required_points=required_points,
            max_tokens_est=max_tokens_est,
            max_duration_s=max_duration_s,
        ):
            if on_event is not None:
                on_event(event)
            if event.result is not None:
                result = event.result
        assert result is not None  # run_events always ends with run_stopped
        return result

    def run_events(
        self,
        user_text: str,
        system_prompt: Optional[str] = None,
        output_schema: Optional[dict[str, Any]] = None,
        grounding: str = "off",
        grounding_config: Optional[GroundingConfig] = None,
        enum_bindings: Optional[dict[str, EnumExtractor]] = None,
        required_points: RequiredPoints = None,
        max_tokens_est: Optional[int] = None,
        max_duration_s: Optional[float] = None,
    ) -> Iterator[RunEvent]:
        """Run the loop, yielding structured events as they happen."""
        if grounding not in ("off", "warn", "retry"):
            raise ValueError(
                f"grounding must be 'off', 'warn' or 'retry', got {grounding!r}"
            )
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=user_text))
        trace: list[TraceEvent] = []

        yield RunEvent("run_started", detail=user_text)
        yield from self._drive(
            messages,
            trace,
            start_step=1,
            max_steps=self.max_steps,
            output_schema=output_schema,
            grounding=grounding,
            grounding_config=grounding_config,
            enum_bindings=enum_bindings,
            required_points=required_points,
            max_tokens_est=max_tokens_est,
            usage=Usage(),
            max_duration_s=max_duration_s,
        )

    def resume(
        self,
        checkpoint_path: str | Path,
        approval_decisions: Optional[dict[str, bool]] = None,
        extra_steps: int = 0,
        on_event: Optional[Callable[[RunEvent], None]] = None,
        output_schema: Optional[dict[str, Any]] = None,
        grounding: str = "off",
        grounding_config: Optional[GroundingConfig] = None,
        enum_bindings: Optional[dict[str, EnumExtractor]] = None,
        required_points: RequiredPoints = None,
        max_tokens_est: Optional[int] = None,
        max_duration_s: Optional[float] = None,
    ) -> RunResult:
        """Continue a checkpointed run. Built on :meth:`resume_events`.

        ``approval_decisions`` maps a pending tool call's id (see
        ``RunResult.pending_calls``) to True (execute it) or False (the
        model receives the usual denial error message). Decisions are
        per call, never per tool name: a key that is not the id of a
        pending call raises ``ValueError``, so a name-keyed or stale
        decisions dict cannot approve calls nobody looked at. ``extra_steps``
        extends the step budget beyond what the original run consumed;
        when 0, this agent's own ``max_steps`` is granted as the
        additional allowance. ``required_points`` and
        ``max_tokens_est`` behave as in :meth:`run`; the token budget
        is compared against the run's accumulated usage, which the
        checkpoint carries over.
        """
        result: Optional[RunResult] = None
        for event in self.resume_events(
            checkpoint_path,
            approval_decisions=approval_decisions,
            extra_steps=extra_steps,
            output_schema=output_schema,
            grounding=grounding,
            grounding_config=grounding_config,
            enum_bindings=enum_bindings,
            required_points=required_points,
            max_tokens_est=max_tokens_est,
            max_duration_s=max_duration_s,
        ):
            if on_event is not None:
                on_event(event)
            if event.result is not None:
                result = event.result
        assert result is not None
        return result

    def resume_events(
        self,
        checkpoint_path: str | Path,
        approval_decisions: Optional[dict[str, bool]] = None,
        extra_steps: int = 0,
        output_schema: Optional[dict[str, Any]] = None,
        grounding: str = "off",
        grounding_config: Optional[GroundingConfig] = None,
        enum_bindings: Optional[dict[str, EnumExtractor]] = None,
        required_points: RequiredPoints = None,
        max_tokens_est: Optional[int] = None,
        max_duration_s: Optional[float] = None,
    ) -> Iterator[RunEvent]:
        """Continue a checkpointed run, yielding events.

        Works on a fresh Agent instance (and therefore a fresh process):
        all state comes from the checkpoint file. If the checkpoint has
        pending approval-required calls and ``approval_decisions`` does
        not cover all of them, the run pauses again (rewriting the
        checkpoint) without executing anything.
        """
        if grounding not in ("off", "warn", "retry"):
            raise ValueError(
                f"grounding must be 'off', 'warn' or 'retry', got {grounding!r}"
            )
        data = load_checkpoint(checkpoint_path)
        # Continued pauses/exhaustion rewrite the same file.
        self.checkpoint_path = str(checkpoint_path)
        messages = [Message.from_dict(d) for d in data["messages"]]
        trace = [TraceEvent.from_span(s) for s in data["trace"]]
        pending = [
            ToolCall(
                id=c["id"], name=c["name"], arguments=c.get("arguments", {})
            )
            for c in data.get("pending_calls", [])
        ]
        steps_used = int(data["steps_used"])
        pending_step = int(data.get("pending_step") or steps_used)
        allowance = extra_steps if extra_steps > 0 else self.max_steps
        budget = steps_used + allowance
        # Usage accumulates across segments; older checkpoints have none.
        usage = Usage.from_dict(data.get("usage") or {})

        decisions = dict(approval_decisions or {})
        unknown = sorted(set(decisions) - {c.id for c in pending})
        if unknown:
            raise ValueError(
                "approval_decisions keys must be ids of pending calls; "
                f"unknown: {unknown}; pending: "
                + ", ".join(f"{c.id} ({c.name})" for c in pending)
            )

        yield RunEvent(
            "run_started",
            detail=f"resumed from checkpoint {checkpoint_path}",
            data={"resumed": True, "steps_used": steps_used},
        )

        if pending:
            missing = [
                c
                for c in pending
                if (tool := self.registry.get(c.name)) is not None
                and tool.approval_required
                and c.id not in decisions
            ]
            if missing:
                trace.append(
                    TraceEvent(
                        "approval",
                        "resume: approval decisions still missing for "
                        + ", ".join(c.name for c in missing),
                        {"pending": [c.name for c in missing]},
                        step=pending_step,
                        name="resume",
                        status="error",
                    )
                )
                result = RunResult(
                    answer=None,
                    stop_reason="awaiting_approval",
                    messages=messages,
                    trace=trace,
                    steps=pending_step,
                    pending_calls=pending,
                    usage=usage,
                )
                self._write_checkpoint(
                    stop_reason="awaiting_approval",
                    messages=messages,
                    trace=trace,
                    steps_used=steps_used,
                    pending_step=pending_step,
                    pending_calls=pending,
                    usage=usage,
                )
                yield RunEvent(
                    "approval_pending",
                    step=pending_step,
                    detail="approval decisions still missing",
                    data={"pending": [c.name for c in missing]},
                )
                yield RunEvent(
                    "run_stopped",
                    step=pending_step,
                    detail="awaiting_approval",
                    data={"stop_reason": "awaiting_approval"},
                    result=result,
                )
                return
            for event, tool_msg in self._run_tool_calls(
                pending, pending_step, trace, decisions=decisions
            ):
                if tool_msg is not None:
                    messages.append(tool_msg)
                yield event

        yield from self._drive(
            messages,
            trace,
            start_step=steps_used + 1,
            max_steps=budget,
            output_schema=output_schema,
            grounding=grounding,
            grounding_config=grounding_config,
            enum_bindings=enum_bindings,
            required_points=required_points,
            max_tokens_est=max_tokens_est,
            usage=usage,
            max_duration_s=max_duration_s,
        )

    # -- the loop itself -----------------------------------------------------

    def _drive(
        self,
        messages: list[Message],
        trace: list[TraceEvent],
        *,
        start_step: int,
        max_steps: int,
        output_schema: Optional[dict[str, Any]],
        grounding: str = "off",
        grounding_config: Optional[GroundingConfig] = None,
        enum_bindings: Optional[dict[str, EnumExtractor]] = None,
        required_points: RequiredPoints = None,
        max_tokens_est: Optional[int] = None,
        usage: Optional[Usage] = None,
        max_duration_s: Optional[float] = None,
    ) -> Iterator[RunEvent]:
        """Run model/tool steps from ``start_step`` to ``max_steps``.

        Shared by fresh runs and resumes; appends to ``messages`` and
        ``trace`` in place and always ends by yielding ``run_stopped``.
        """
        specs = self.registry.specs()
        validation_failures = 0
        grounding_retried = False
        last_grounding_report: Optional[GroundingReport] = None
        last_coverage_report: Optional[CoverageReport] = None
        if usage is None:
            usage = Usage()
        drive_started = time.perf_counter()
        duration_base = usage.duration_ms
        if max_duration_s is not None and not max_duration_s > 0:
            raise ValueError("max_duration_s must be > 0")

        def stamp_duration() -> None:
            usage.duration_ms = round(
                duration_base + (time.perf_counter() - drive_started) * 1000,
                2,
            )

        step = start_step
        while step <= max_steps:
            # --- token budget gate (before each model call) ---
            # The first model call of the whole run always happens:
            # with zero calls there is nothing to stop *from*. After
            # that, once the running estimate has crossed the budget,
            # the run stops instead of spending another call.
            budget_detail: Optional[str] = None
            budget_kind = ""
            if (
                max_tokens_est is not None
                and usage.model_calls >= 1
                and usage.total_tokens_est >= max_tokens_est
            ):
                budget_kind = "tokens_est"
                budget_detail = (
                    f"step {step}: estimated token total "
                    f"{usage.total_tokens_est} reached budget "
                    f"{max_tokens_est} before the model call; stopping"
                )
            elif (
                max_duration_s is not None
                and time.perf_counter() - drive_started >= max_duration_s
            ):
                budget_kind = "duration_s"
                budget_detail = (
                    f"step {step}: wall-clock budget of {max_duration_s}s "
                    "elapsed before the model call; stopping"
                )
            if budget_detail is not None:
                stamp_duration()
                trace.append(
                    TraceEvent(
                        "stop",
                        budget_detail,
                        {
                            "stop_reason": "budget_exceeded",
                            "budget": budget_kind,
                            "usage": usage.to_dict(),
                        },
                        step=step,
                        status="error",
                    )
                )
                result = RunResult(
                    answer=None,
                    stop_reason="budget_exceeded",
                    messages=messages,
                    trace=trace,
                    steps=step - 1,
                    grounding_report=last_grounding_report,
                    coverage_report=last_coverage_report,
                    usage=usage,
                )
                self._write_checkpoint(
                    stop_reason="budget_exceeded",
                    messages=messages,
                    trace=trace,
                    steps_used=step - 1,
                    pending_step=None,
                    pending_calls=[],
                    usage=usage,
                )
                yield RunEvent(
                    "run_stopped",
                    step=step,
                    detail="budget_exceeded",
                    data={"stop_reason": "budget_exceeded"},
                    result=result,
                )
                return
            # --- context policy hook (before each model call) ---
            # The policy shapes the model's *view* only. ``messages``
            # stays the full history: grounding, dynamic enums, the
            # checkpoint and RunResult.messages all read it.
            view = messages
            if self.context_policy is not None:
                view, dropped = self.context_policy.apply(list(messages))
                if dropped:
                    trace.append(
                        TraceEvent(
                            "context_trimmed",
                            f"step {step}: context policy dropped {dropped} "
                            "old message(s)",
                            {"dropped": dropped},
                            step=step,
                            name="context_policy",
                        )
                    )
                    yield RunEvent(
                        "context_trimmed",
                        step=step,
                        name="context_policy",
                        detail=f"dropped {dropped} old message(s)",
                        data={"dropped": dropped},
                    )

            # --- model call (with bounded retry on transient errors) ---
            trace.append(
                TraceEvent("model_call", f"step {step}: calling model", step=step)
            )
            prompt_est = estimate_tokens(view)
            started = time.perf_counter()
            try:
                response = self._complete_with_retry(view, specs, step, trace)
            except Exception as exc:
                duration = (time.perf_counter() - started) * 1000
                usage.model_calls += 1
                usage.prompt_tokens_est += prompt_est
                stamp_duration()
                trace.append(
                    TraceEvent(
                        "stop",
                        f"step {step}: model failed after retries: {exc}",
                        {"stop_reason": "model_error"},
                        step=step,
                        duration_ms=round(duration, 2),
                        status="error",
                    )
                )
                result = RunResult(
                    answer=None,
                    stop_reason="model_error",
                    messages=messages,
                    trace=trace,
                    steps=step,
                    usage=usage,
                )
                yield RunEvent(
                    "run_stopped",
                    step=step,
                    detail="model_error",
                    data={"stop_reason": "model_error"},
                    result=result,
                )
                return
            duration = (time.perf_counter() - started) * 1000
            usage.model_calls += 1
            usage.prompt_tokens_est += prompt_est
            usage.completion_tokens_est += estimate_tokens(
                [
                    Message(
                        role="assistant",
                        content=response.content,
                        tool_calls=list(response.tool_calls),
                    )
                ]
            )
            for event in self._pending_retry_events:
                yield event
            self._pending_retry_events = []

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=list(response.tool_calls),
                )
            )
            yield RunEvent(
                "model_responded",
                step=step,
                detail=response.content[:200],
                data={"tool_calls": [c.name for c in response.tool_calls]},
                duration_ms=round(duration, 2),
            )

            if not response.tool_calls:
                # --- final answer (optionally schema-validated) ---
                parsed = None
                if output_schema is not None:
                    schema = output_schema
                    if enum_bindings:
                        schema = resolve_enum_bindings(
                            output_schema,
                            enum_bindings,
                            tool_corpus(messages),
                        )
                    parsed, errors = validate_output(
                        response.content, schema
                    )
                    if errors:
                        validation_failures += 1
                        trace.append(
                            TraceEvent(
                                "output_validation",
                                f"step {step}: final answer failed output "
                                f"validation: {'; '.join(errors)}",
                                {
                                    "errors": errors,
                                    "attempt": validation_failures,
                                },
                                step=step,
                                status="error",
                            )
                        )
                        yield RunEvent(
                            "output_validation_failed",
                            step=step,
                            detail="; ".join(errors),
                            data={
                                "errors": errors,
                                "attempt": validation_failures,
                            },
                        )
                        if validation_failures > self.output_validation_retries:
                            stamp_duration()
                            trace.append(
                                TraceEvent(
                                    "stop",
                                    f"step {step}: output validation failed "
                                    f"{validation_failures} times; giving up",
                                    {"stop_reason": "output_validation_failed"},
                                    step=step,
                                    status="error",
                                )
                            )
                            result = RunResult(
                                answer=None,
                                stop_reason="output_validation_failed",
                                messages=messages,
                                trace=trace,
                                steps=step,
                                validation_errors=errors,
                                usage=usage,
                            )
                            yield RunEvent(
                                "run_stopped",
                                step=step,
                                detail="output_validation_failed",
                                data={"stop_reason": "output_validation_failed"},
                                result=result,
                            )
                            return
                        messages.append(
                            Message(
                                role="user",
                                content=(
                                    "Your previous answer did not satisfy the "
                                    "required output format. Validation errors: "
                                    + "; ".join(errors)
                                    + ". Reply again with ONLY a JSON value "
                                    "that satisfies the schema."
                                ),
                            )
                        )
                        step += 1
                        continue

                # --- grounding + coverage check (optional) ---
                if grounding != "off" or required_points is not None:
                    corpus = tool_corpus(messages)
                    report: Optional[GroundingReport] = None
                    if grounding != "off":
                        report = check_grounding(
                            response.content,
                            tool_evidence(messages),
                            grounding_config,
                        )
                        last_grounding_report = report
                    coverage: Optional[CoverageReport] = None
                    if required_points is not None:
                        required = (
                            required_points(corpus)
                            if callable(required_points)
                            else required_points
                        )
                        coverage = check_coverage(
                            response.content, list(required)
                        )
                        last_coverage_report = coverage
                    quality = AnswerQualityReport(
                        grounding=report, coverage=coverage
                    )
                    data: dict[str, Any] = {}
                    detail_parts: list[str] = []
                    if report is not None:
                        data.update(report.to_dict())
                        detail_parts.append(
                            f"grounding check: "
                            f"{len(report.grounded)}/{report.total} "
                            "claim(s) grounded"
                            + (
                                "; ungrounded: "
                                + ", ".join(
                                    c.text for c in report.ungrounded
                                )
                                if report.ungrounded
                                else ""
                            )
                            + (
                                "; unverified: "
                                + ", ".join(
                                    c.text for c in report.unverified
                                )
                                if report.unverified
                                else ""
                            )
                        )
                    if coverage is not None:
                        data["coverage"] = coverage.to_dict()
                        detail_parts.append(
                            f"coverage: "
                            f"{len(coverage.present)}/{coverage.total} "
                            "required point(s) present"
                            + (
                                "; missing: "
                                + ", ".join(coverage.missing)
                                if coverage.missing
                                else ""
                            )
                        )
                    has_problems = bool(
                        (report is not None and report.ungrounded)
                        or (coverage is not None and coverage.missing)
                    )
                    trace.append(
                        TraceEvent(
                            "grounding_check",
                            f"step {step}: " + "; ".join(detail_parts),
                            data,
                            step=step,
                            status="ok" if not has_problems else "error",
                        )
                    )
                    yield RunEvent(
                        "grounding_checked",
                        step=step,
                        detail="; ".join(detail_parts),
                        data=quality.to_dict(),
                    )
                    if (
                        has_problems
                        and grounding == "retry"
                        and not grounding_retried
                    ):
                        grounding_retried = True
                        feedback_parts: list[str] = []
                        if report is not None and report.ungrounded:
                            feedback_parts.append(
                                "Your previous answer contains claims "
                                "that do not appear in the tool "
                                "results: "
                                + ", ".join(
                                    c.text for c in report.ungrounded
                                )
                                + ". Rewrite your answer using only "
                                "facts from the tool results."
                            )
                        if coverage is not None and coverage.missing:
                            feedback_parts.append(
                                "You omitted: "
                                + ", ".join(coverage.missing)
                                + ". These items are in the tool "
                                "results and a complete answer must "
                                "cover every one of them. Include "
                                "them, using the names exactly as "
                                "the tools returned them — do not "
                                "drop items to avoid mistakes."
                            )
                        messages.append(
                            Message(
                                role="user",
                                content=" ".join(feedback_parts),
                            )
                        )
                        step += 1
                        continue

                stamp_duration()
                trace.append(
                    TraceEvent(
                        "stop",
                        f"step {step}: model returned a final answer",
                        {"stop_reason": "final_answer"},
                        step=step,
                    )
                )
                result = RunResult(
                    answer=response.content,
                    stop_reason="final_answer",
                    messages=messages,
                    trace=trace,
                    steps=step,
                    output=parsed,
                    grounding_report=last_grounding_report,
                    coverage_report=last_coverage_report,
                    usage=usage,
                )
                yield RunEvent(
                    "run_stopped",
                    step=step,
                    detail="final_answer",
                    data={"stop_reason": "final_answer"},
                    result=result,
                )
                return

            # --- approval pause (checkpoint mode, no callback) ---
            if self._needs_approval_pause(response.tool_calls):
                names = [c.name for c in response.tool_calls]
                trace.append(
                    TraceEvent(
                        "approval",
                        f"step {step}: pausing for approval decisions "
                        f"on: {', '.join(names)}",
                        {"pending": names},
                        step=step,
                        name="checkpoint",
                    )
                )
                trace.append(
                    TraceEvent(
                        "stop",
                        f"step {step}: awaiting approval; checkpoint "
                        "written",
                        {"stop_reason": "awaiting_approval"},
                        step=step,
                    )
                )
                stamp_duration()
                result = RunResult(
                    answer=None,
                    stop_reason="awaiting_approval",
                    messages=messages,
                    trace=trace,
                    steps=step,
                    pending_calls=list(response.tool_calls),
                    usage=usage,
                )
                self._write_checkpoint(
                    stop_reason="awaiting_approval",
                    messages=messages,
                    trace=trace,
                    steps_used=step,
                    pending_step=step,
                    pending_calls=list(response.tool_calls),
                    usage=usage,
                )
                yield RunEvent(
                    "approval_pending",
                    step=step,
                    detail="awaiting approval decisions",
                    data={"pending": names},
                )
                yield RunEvent(
                    "run_stopped",
                    step=step,
                    detail="awaiting_approval",
                    data={"stop_reason": "awaiting_approval"},
                    result=result,
                )
                return

            # --- tool calls (parallel; results in request order) ---
            for event, tool_msg in self._run_tool_calls(response.tool_calls, step, trace):
                if tool_msg is not None:
                    messages.append(tool_msg)
                yield event
            step += 1

        stamp_duration()
        trace.append(
            TraceEvent(
                "stop",
                f"max_steps ({max_steps}) reached without a final answer",
                {"stop_reason": "max_steps"},
                step=max_steps,
            )
        )
        result = RunResult(
            answer=None,
            stop_reason="max_steps",
            messages=messages,
            trace=trace,
            steps=max_steps,
            grounding_report=last_grounding_report,
            coverage_report=last_coverage_report,
            usage=usage,
        )
        self._write_checkpoint(
            stop_reason="max_steps",
            messages=messages,
            trace=trace,
            steps_used=max_steps,
            pending_step=None,
            pending_calls=[],
            usage=usage,
        )
        yield RunEvent(
            "run_stopped",
            step=max_steps,
            detail="max_steps",
            data={"stop_reason": "max_steps"},
            result=result,
        )

    def _needs_approval_pause(self, calls: list[ToolCall]) -> bool:
        """True when this turn must pause for out-of-band approval.

        Pausing only happens in checkpoint mode (``checkpoint_path``
        set) with no synchronous callback; otherwise the approval gate
        decides inline (callback) or denies (neither configured).
        """
        if self.checkpoint_path is None or self.approval_callback is not None:
            return False
        return any(
            (tool := self.registry.get(c.name)) is not None
            and tool.approval_required
            for c in calls
        )

    def _write_checkpoint(
        self,
        *,
        stop_reason: str,
        messages: list[Message],
        trace: list[TraceEvent],
        steps_used: int,
        pending_step: Optional[int],
        pending_calls: list[ToolCall],
        usage: Optional[Usage] = None,
    ) -> None:
        """Serialize the full run state to ``self.checkpoint_path``.

        No-op when checkpointing is not configured. The format is plain
        JSON: messages and trace spans use the same dict shapes as
        :meth:`Message.to_dict` and :meth:`TraceEvent.to_span`, so a
        checkpoint round-trips exactly. The usage block is additive:
        checkpoints written before it existed simply lack the key, and
        resuming one starts the accounting from zero.
        """
        if self.checkpoint_path is None:
            return
        payload = {
            "version": CHECKPOINT_VERSION,
            "stop_reason": stop_reason,
            "steps_used": steps_used,
            "pending_step": pending_step,
            "pending_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments}
                for c in pending_calls
            ],
            "messages": [m.to_dict() for m in messages],
            "trace": [e.to_span() for e in trace],
            "usage": usage.to_dict() if usage is not None else None,
        }
        path = Path(self.checkpoint_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: write a temp file in the same directory, fsync
        # it, then os.replace() it over the target. A crash at any
        # point leaves either the old checkpoint or the new one, never
        # a truncated mix.
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # -- internals ---------------------------------------------------------

    def _complete_with_retry(
        self,
        messages: list[Message],
        specs: list[dict[str, Any]],
        step: int,
        trace: list[TraceEvent],
    ) -> ModelResponse:
        self._pending_retry_events = []
        attempt = 0
        while True:
            try:
                return self.model.complete(messages, specs)
            except Exception:
                attempt += 1
                if attempt > self.model_retries:
                    raise
                delay = self.retry_backoff_s * (2 ** (attempt - 1))
                trace.append(
                    TraceEvent(
                        "model_retry",
                        f"step {step}: model error, retry {attempt}/"
                        f"{self.model_retries} after {delay:.2f}s",
                        {"attempt": attempt},
                        step=step,
                        status="error",
                    )
                )
                self._pending_retry_events.append(
                    RunEvent(
                        "model_retry",
                        step=step,
                        detail=f"retry {attempt}/{self.model_retries}",
                        data={"attempt": attempt, "delay_s": delay},
                    )
                )
                if delay > 0:
                    time.sleep(delay)

    def _run_tool_calls(
        self,
        calls: list[ToolCall],
        step: int,
        trace: list[TraceEvent],
        decisions: Optional[dict[str, bool]] = None,
    ) -> Iterator[tuple[RunEvent, Optional[Message]]]:
        """Execute one turn's tool calls concurrently.

        Yields ``(event, message_or_None)`` pairs: progress events first
        (in request order), then one event per finished call together with
        its tool message, also in request order. ``decisions`` (used when
        resuming a checkpoint) supplies out-of-band approval verdicts,
        keyed by call id.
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
            if tool is not None and tool.approval_required:
                yield from self._approval_gate(
                    idx, call, tool, step, trace, outcomes, decisions=decisions
                )
                if idx in outcomes:
                    continue
            runnable.append((idx, call))

        if runnable:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(runnable)
            ) as pool:
                futures = {
                    idx: pool.submit(self._execute, call, step, trace)
                    for idx, call in runnable
                }
                for idx, _call in runnable:
                    outcomes[idx] = futures[idx].result()

        for idx, call in enumerate(calls):
            msg = outcomes[idx]
            span = self._span_for(call, step)
            if msg.is_error:
                yield (
                    RunEvent(
                        "tool_failed",
                        step=step,
                        name=call.name,
                        detail=msg.content[:200],
                        duration_ms=span,
                    ),
                    msg,
                )
            else:
                yield (
                    RunEvent(
                        "tool_finished",
                        step=step,
                        name=call.name,
                        detail=msg.content[:200],
                        duration_ms=span,
                    ),
                    msg,
                )

    def _approval_gate(
        self,
        idx: int,
        call: ToolCall,
        tool: Tool,
        step: int,
        trace: list[TraceEvent],
        outcomes: dict[int, Message],
        decisions: Optional[dict[str, bool]] = None,
    ) -> Iterator[tuple[RunEvent, Optional[Message]]]:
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
        approved: Optional[bool] = None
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
            text = (
                f"error: tool {call.name} requires approval and it was "
                "denied; the tool was not executed"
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

    def _span_for(self, call: ToolCall, step: int) -> Optional[float]:
        return self._durations.pop((step, call.id), None)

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

        error = tool.validate(call.arguments)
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

        try:
            value = self._call_with_timeout(tool, call.arguments)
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
        except Exception as exc:  # tool bugs must not crash the loop
            return fail(f"error: tool {call.name} raised {type(exc).__name__}: {exc}")

        # A tool may return {"content": ..., "trace_data": {...}} to
        # attach metadata to its trace span (used by sub-agent
        # delegation to report the child's step count). Any other dict
        # is JSON-serialized as the result, as before.
        extra_span_data: dict[str, Any] = {}
        if (
            isinstance(value, dict)
            and "content" in value
            and set(value) <= {"content", "trace_data"}
        ):
            extra_span_data = dict(value.get("trace_data") or {})
            value = value["content"]

        if isinstance(value, str):
            content = value
        else:
            content = json.dumps(value, ensure_ascii=False)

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

    def _call_with_timeout(self, tool: Tool, arguments: dict[str, Any]) -> Any:
        """Run ``tool`` on a daemon thread and wait up to its timeout.

        A daemon thread rather than a ThreadPoolExecutor worker:
        executor workers are joined at interpreter exit, so one stuck
        call would keep the whole process alive. On timeout the thread
        is abandoned — not cancelled; Python has no way to do that —
        and :class:`_ToolTimeout` carries its handle so the caller can
        report it and refuse identical retries.
        """
        timeout = tool.timeout_s if tool.timeout_s is not None else self.tool_timeout_s
        call = _ToolWorker(tool, arguments)
        worker = threading.Thread(
            target=call.run, name=f"tool-{tool.name}", daemon=True
        )
        worker.start()
        if not call.done.wait(timeout):
            raise _ToolTimeout(call, timeout)
        if call.error is not None:
            raise call.error
        return call.value


def format_trace(trace: list[TraceEvent]) -> str:
    """Render a trace as plain text for the CLI demo."""
    return "\n".join(str(event) for event in trace)


__all__ = [
    "Agent",
    "ApprovalCallback",
    "CHECKPOINT_VERSION",
    "CheckpointError",
    "ContextPolicy",
    "Message",
    "Model",
    "ModelResponse",
    "RunEvent",
    "RunResult",
    "TokenBudgetContextPolicy",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "TraceEvent",
    "Usage",
    "estimate_tokens",
    "format_trace",
    "load_checkpoint",
    "validate_checkpoint",
    "trace_to_json",
]
