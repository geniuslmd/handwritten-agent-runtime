"""Minimal agent runtime: no agent framework, no third-party dependencies.

"Hand-written" in this project means the runtime logic is implemented
directly against the model APIs (HTTP + JSON) using only the standard
library. The agent loop is the classic ReAct skeleton, written out:

    model -> (tool_calls?) -> validate -> execute -> tool messages -> model -> ...

On top of that skeleton this runtime adds the pieces that current
(2025-2026) agent frameworks treat as standard, each implemented from
scratch with the standard library only:

- **Parallel tool calls** — calls from one model turn may run
  concurrently (by default only consecutive ``read_only`` calls; see
  ``tool_concurrency``); results come back in request order.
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
  model's final answer as JSON against a schema subset (see
  :mod:`handwritten_agent_runtime.validation`); failures are fed back
  for a bounded number of retries, then the run stops as ``output_validation_failed``. Schema
  fields may use a *dynamic enum* (``enum_from`` + ``enum_bindings``):
  the allowed values are computed from this run's tool results, so a
  field can only take values a tool actually returned.
- **Grounding check** — ``run(..., grounding="warn" | "retry")``
  extracts the verifiable claims of the final answer (unit-anchored
  numbers by default; domain names such as rail lines through a
  vocabulary plugin) and checks each against the run's tool results
  (see :mod:`handwritten_agent_runtime.grounding`). ``warn`` records a
  :class:`~handwritten_agent_runtime.grounding.GroundingReport` in the
  trace and on the result; ``retry`` additionally feeds the ungrounded
  claims back and lets the model rewrite its answer once.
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
  (only when an output schema was given), ``budget_exceeded``
  (only when a token or wall-clock budget was given), or
  ``checkpoint_error`` (only in checkpoint mode: a checkpoint could
  not be written, so the run stopped rather than run tools a resume
  would not know about).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .checkpoint import (
    _ACTIVE_RUNS,
    CHECKPOINT_VERSION,
    CheckpointError,
    check_checkpoint_path,
    claim_checkpoint,
    load_checkpoint,
    new_owner,
    overwrite_refusal,
    owner_alive,
    set_aside_stale,
    validate_checkpoint,
    write_checkpoint_file,
)
from .context import ContextPolicy, TokenBudgetContextPolicy, estimate_tokens
from .execution import ApprovalCallback, ToolExecutor
from .grounding import (
    AnswerQualityReport,
    CoverageReport,
    GroundingConfig,
    GroundingReport,
    check_coverage,
    check_grounding,
    tool_corpus,
    tool_evidence,
    user_texts,
)
from .messages import Message, Model, ModelResponse, ToolCall
from .registry import Tool, ToolRegistry
from .trace import RunEvent, TraceEvent, format_trace, trace_to_json
from .validation import EnumExtractor, resolve_enum_bindings, validate_output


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

    def add(self, other: Usage) -> None:
        """Count another run's model calls and tokens (not its wall
        clock, which overlaps this run's) into this usage."""
        self.model_calls += other.model_calls
        self.prompt_tokens_est += other.prompt_tokens_est
        self.completion_tokens_est += other.completion_tokens_est

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_calls": self.model_calls,
            "prompt_tokens_est": self.prompt_tokens_est,
            "completion_tokens_est": self.completion_tokens_est,
            "total_tokens_est": self.total_tokens_est,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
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
    answer: str | None
    stop_reason: str  # "final_answer" | "max_steps" | "model_error" |
    #                   "awaiting_approval" | "output_validation_failed" |
    #                   "budget_exceeded" | "checkpoint_error"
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
    grounding_report: GroundingReport | None = None
    # The coverage report of the final check, when the run was given
    # required_points; None otherwise.
    coverage_report: CoverageReport | None = None
    # Accumulated usage (estimated tokens, model calls, wall clock);
    # always set for runs driven by Agent, None for hand-built results.
    usage: Usage | None = None
    # stop_reason == "checkpoint_error" after a tool turn: where the
    # run's last checkpoint now is. It predates calls that already ran,
    # so it was renamed to "<name>.stale-<time>-<random>" to keep it from
    # being resumed; if renaming failed it is still at the checkpoint
    # path (see the trace) and must not be resumed. None otherwise.
    stale_checkpoint: str | None = None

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


# HTTP statuses worth retrying: timeouts, rate limits, server-side
# overload. Other 4xx (bad request, auth, not found) will fail again.
_TRANSIENT_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def is_transient_model_error(exc: BaseException) -> bool:
    """Default classifier for :attr:`Agent.is_transient_error`.

    - An exception with a boolean ``transient`` attribute decides for
      itself (:class:`~handwritten_agent_runtime.models.TransientModelError`
      sets it to True; replay mismatches to False).
    - ``urllib.error.HTTPError``: transient for 408, 425, 429 and 5xx
      gateway/overload statuses (500, 502, 503, 504) only.
    - Connection failures and timeouts (``URLError``,
      ``ConnectionError``, ``TimeoutError``) are transient.
    - Anything else — a bug, a malformed response, a bad request — is
      not: retrying would fail the same way, so the run stops at once.
    """
    flag = getattr(exc, "transient", None)
    if isinstance(flag, bool):
        return flag
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _TRANSIENT_HTTP_STATUS
    return isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError))


@dataclass(frozen=True)
class RunOptions:
    """Per-run options shared by :meth:`Agent.run`, :meth:`Agent.resume`
    and their streaming twins.

    Pass an instance as ``options=``, or pass any field as a keyword
    argument (``agent.run(q, grounding="warn")``); keywords override
    the fields of ``options``.

    - ``output_schema`` — validate the final answer as JSON against a
      schema-lite (see :mod:`handwritten_agent_runtime.validation`).
    - ``grounding`` — "off" (default), "warn" (check the final
      answer's claims against the tool results and record the report)
      or "retry" (additionally feed ungrounded claims back once and
      let the model rewrite its answer).
    - ``grounding_config`` — vocabulary and aliases for the check.
    - ``enum_bindings`` — maps dynamic-enum names in ``output_schema``
      to extractor functions over the run's tool-result texts.
    - ``required_points`` — a list of points the final answer must
      cover, or a callable deriving them from the run's tool-result
      texts; enables the coverage check (recorded whenever given;
      omissions are fed back only in grounding ``retry`` mode).
    - ``max_tokens_est`` — stop as ``budget_exceeded`` once the
      estimated token total crosses it before a model call.
    - ``max_duration_s`` — wall-clock budget for this call: once it
      has elapsed, the run stops as ``budget_exceeded`` before its
      next model call (an in-flight model or tool call is not
      interrupted).
    """

    output_schema: dict[str, Any] | None = None
    grounding: str = "off"
    grounding_config: GroundingConfig | None = None
    enum_bindings: dict[str, EnumExtractor] | None = None
    required_points: RequiredPoints = None
    max_tokens_est: int | None = None
    max_duration_s: float | None = None

    def __post_init__(self) -> None:
        if self.grounding not in ("off", "warn", "retry"):
            raise ValueError(
                f"grounding must be 'off', 'warn' or 'retry', got {self.grounding!r}"
            )
        if self.max_duration_s is not None and not self.max_duration_s > 0:
            raise ValueError("max_duration_s must be > 0")

    @classmethod
    def merge(
        cls, options: RunOptions | None, overrides: dict[str, Any]
    ) -> RunOptions:
        """``options`` (or the defaults) with ``overrides`` applied.

        An unknown keyword raises ``TypeError``, like any misspelled
        keyword argument would.
        """
        return replace(options or cls(), **overrides)


@dataclass
class _RunState:
    """Mutable state of one drive of the loop (a run or a resume)."""

    messages: list[Message]
    trace: list[TraceEvent]
    usage: Usage
    opts: RunOptions
    started: float = field(default_factory=time.perf_counter)
    validation_failures: int = 0
    grounding_retried: bool = False
    grounding_report: GroundingReport | None = None
    coverage_report: CoverageReport | None = None
    # an "in_progress" checkpoint of this run is on disk
    progress_written: bool = False
    # who is running: recorded in every checkpoint this run writes
    owner: dict[str, Any] = field(default_factory=new_owner)
    # set when a checkpoint write failed; the run stops as checkpoint_error
    checkpoint_error: str | None = None
    # where this run writes checkpoints (None: checkpointing off); a
    # resume writes to the path it resumed, without touching the Agent
    checkpoint_path: str | None = None
    # run ids whose checkpoint at checkpoint_path this run may replace,
    # besides its own: the run it resumed
    adopted_run_ids: set[str | None] = field(default_factory=set)
    # set aside or left behind by a failed post-turn checkpoint
    stale_checkpoint: str | None = None

    def __post_init__(self) -> None:
        self.duration_base = self.usage.duration_ms

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    def stamp_duration(self) -> None:
        self.usage.duration_ms = round(
            self.duration_base + self.elapsed_s() * 1000, 2
        )


class Agent:
    """The hand-written agent loop, with the 2025-era harness pieces.

    Approval semantics: a tool marked ``approval_required`` is executed
    only with consent. If an ``approval_callback`` is set, it decides
    synchronously (default deny on any doubt). If no callback is set
    *and* ``checkpoint_path`` is set, the run instead pauses: it stops
    with ``stop_reason == "awaiting_approval"``, writes a checkpoint, and
    waits for :meth:`resume` to supply the decisions. Without either,
    approval-required calls are denied.

    Checkpoint semantics (``checkpoint_path`` set): besides pauses,
    ``max_steps`` and budget stops, the run checkpoints after every
    tool turn (``in_progress``) and on ``model_error``, and removes the
    file when it ends with a final answer or failed output validation.
    A paused checkpoint lists the calls that were approval-gated when
    it was written (``awaiting_approval``); resuming runs each of them
    only with an explicit True decision, whatever the resuming
    process's registry says. Without one the run pauses again.

    Retry semantics: a model call that raises is retried up to
    ``model_retries`` times with exponential backoff only if
    ``is_transient_error(exc)`` says so (default:
    :func:`is_transient_model_error`); any other error stops the run
    as ``model_error`` at once.

    Tool-call ids: the ids in one model turn must be unique and must
    not repeat an id from an earlier turn, because approval decisions
    and tool results are keyed by id. A missing or reused id is
    replaced (``<id>~<n>``) before the call is recorded, and the
    renaming is noted in the trace.

    Concurrency: ``tool_concurrency="read_only"`` (default) runs
    consecutive calls to ``read_only`` tools in one turn concurrently
    and every other call alone, in request order; "all" runs the whole
    turn concurrently, "none" serially. Results always come back in
    request order. While a timed-out call to a tool that is not
    read-only is still running (it cannot be stopped), new calls to
    such tools are refused, so outside "all" mode two of them never
    run at the same time.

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
        approval_callback: ApprovalCallback | None = None,
        context_policy: ContextPolicy | None = None,
        max_tool_result_chars: int = 4000,
        model_retries: int = 2,
        retry_backoff_s: float = 0.5,
        checkpoint_path: str | Path | None = None,
        output_validation_retries: int = 2,
        is_transient_error: Callable[[BaseException], bool] = is_transient_model_error,
        tool_concurrency: str = "read_only",
        overwrite_checkpoint: bool = False,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.context_policy = context_policy
        self.model_retries = model_retries
        self.retry_backoff_s = retry_backoff_s
        if checkpoint_path is not None:
            check_checkpoint_path(checkpoint_path)
        self.checkpoint_path = (
            str(checkpoint_path) if checkpoint_path is not None else None
        )
        self.overwrite_checkpoint = overwrite_checkpoint
        self.output_validation_retries = output_validation_retries
        self.is_transient_error = is_transient_error
        self._executor = ToolExecutor(
            registry,
            tool_timeout_s=tool_timeout_s,
            approval_callback=approval_callback,
            max_tool_result_chars=max_tool_result_chars,
            tool_concurrency=tool_concurrency,
        )
        self._pending_retry_events: list[RunEvent] = []

    # Tool-execution settings live on the executor; these keep them
    # readable and assignable on the agent.
    @property
    def tool_timeout_s(self) -> float:
        return self._executor.tool_timeout_s

    @tool_timeout_s.setter
    def tool_timeout_s(self, value: float) -> None:
        self._executor.tool_timeout_s = value

    @property
    def approval_callback(self) -> ApprovalCallback | None:
        return self._executor.approval_callback

    @approval_callback.setter
    def approval_callback(self, value: ApprovalCallback | None) -> None:
        self._executor.approval_callback = value

    @property
    def max_tool_result_chars(self) -> int:
        return self._executor.max_tool_result_chars

    @max_tool_result_chars.setter
    def max_tool_result_chars(self, value: int) -> None:
        self._executor.max_tool_result_chars = value

    # -- public API --------------------------------------------------------

    def run(
        self,
        user_text: str,
        system_prompt: str | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
        options: RunOptions | None = None,
        **overrides: Any,
    ) -> RunResult:
        """Run to completion. Built on top of :meth:`run_events`.

        Per-run options (output schema, grounding, coverage, budgets)
        are described on :class:`RunOptions`; pass them as ``options=``
        or as keyword arguments.
        """
        return _collect(
            self.run_events(user_text, system_prompt, options, **overrides),
            on_event,
        )

    def run_events(
        self,
        user_text: str,
        system_prompt: str | None = None,
        options: RunOptions | None = None,
        **overrides: Any,
    ) -> Iterator[RunEvent]:
        """Run the loop, yielding structured events as they happen.

        Raises :class:`CheckpointError` at once, before anything runs,
        when ``checkpoint_path`` already holds a checkpoint (of an
        earlier or another run: a fresh run would overwrite it, losing
        a paused run's pending calls) or any other file, unless the
        Agent was created with ``overwrite_checkpoint=True``.
        """
        opts = RunOptions.merge(options, overrides)
        if self.checkpoint_path is not None and not self.overwrite_checkpoint:
            refusal = overwrite_refusal(self.checkpoint_path, set())
            if refusal is not None:
                raise CheckpointError(refusal)
        return self._run_events(user_text, system_prompt, opts)

    def resume(
        self,
        checkpoint_path: str | Path,
        approval_decisions: dict[str, bool] | None = None,
        extra_steps: int = 0,
        on_event: Callable[[RunEvent], None] | None = None,
        options: RunOptions | None = None,
        *,
        force: bool = False,
        **overrides: Any,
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
        additional allowance. Options behave as in :meth:`run`; the
        token budget is compared against the run's accumulated usage,
        which the checkpoint carries over.
        """
        return _collect(
            self.resume_events(
                checkpoint_path,
                approval_decisions,
                extra_steps,
                options,
                force=force,
                **overrides,
            ),
            on_event,
        )

    def resume_events(
        self,
        checkpoint_path: str | Path,
        approval_decisions: dict[str, bool] | None = None,
        extra_steps: int = 0,
        options: RunOptions | None = None,
        *,
        force: bool = False,
        **overrides: Any,
    ) -> Iterator[RunEvent]:
        """Continue a checkpointed run, yielding events.

        Works on a fresh Agent instance (and therefore a fresh process):
        all state comes from the checkpoint file. If the checkpoint has
        pending approval-required calls and ``approval_decisions`` does
        not cover all of them, the run pauses again (rewriting the
        checkpoint) without executing anything.

        Otherwise the checkpoint is consumed before any pending call
        runs: it is atomically renamed to ``<name>.consumed`` (see
        :func:`~handwritten_agent_runtime.checkpoint.claim_checkpoint`),
        and resuming it again raises :class:`CheckpointError`. After
        every tool turn (the resumed calls included) the run writes an
        ``in_progress`` checkpoint at the same path, and a model error
        writes a ``model_error`` one, so a failure or interrupt after
        the claim still leaves a checkpoint, and resuming it does not
        run calls that already ran. A pause or another resumable stop
        rewrites it too; a run that ends (final answer, failed output
        validation) removes it. Each checkpoint resumes once in turn.
        A False decision is honoured for every pending call, gated or
        not; True only matters for approval-required tools.
        """
        opts = RunOptions.merge(options, overrides)
        return self._resume_events(
            checkpoint_path, dict(approval_decisions or {}), extra_steps, opts, force
        )

    # -- the loop itself -----------------------------------------------------

    def _run_events(
        self, user_text: str, system_prompt: str | None, opts: RunOptions
    ) -> Iterator[RunEvent]:
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=user_text))
        run = _RunState(
            messages=messages,
            trace=[],
            usage=Usage(),
            opts=opts,
            checkpoint_path=self.checkpoint_path,
        )
        _ACTIVE_RUNS.add(run.owner["run_id"])
        try:
            yield RunEvent("run_started", detail=user_text)
            yield from self._drive(run, start_step=1, max_steps=self.max_steps)
        finally:
            _ACTIVE_RUNS.discard(run.owner["run_id"])

    def _resume_events(
        self,
        checkpoint_path: str | Path,
        decisions: dict[str, bool],
        extra_steps: int,
        opts: RunOptions,
        force: bool = False,
    ) -> Iterator[RunEvent]:
        owner = new_owner()
        _ACTIVE_RUNS.add(owner["run_id"])
        try:
            yield from self._resume_run(
                checkpoint_path, decisions, extra_steps, opts, force, owner
            )
        finally:
            _ACTIVE_RUNS.discard(owner["run_id"])

    def _resume_run(
        self,
        checkpoint_path: str | Path,
        decisions: dict[str, bool],
        extra_steps: int,
        opts: RunOptions,
        force: bool,
        owner: dict[str, Any],
    ) -> Iterator[RunEvent]:
        data = load_checkpoint(checkpoint_path)
        if data["stop_reason"] == "in_progress" and not force:
            alive = owner_alive(data.get("owner"))
            if alive is not False:
                owner = data.get("owner") or {}
                who = (
                    f"host {owner.get('host')!r}, pid {owner.get('pid')}, "
                    f"run {owner.get('run_id')}"
                )
                state = (
                    "is still running"
                    if alive
                    else "cannot be checked from here"
                )
                raise CheckpointError(
                    f"checkpoint {checkpoint_path} is an in-progress checkpoint "
                    f"whose run ({who}) {state}; resuming it now could run "
                    "tool calls twice. Pass force=True if that run is "
                    "known to be gone."
                )
        # Continued pauses/exhaustion rewrite the same file. The path
        # belongs to this resume, not to the Agent: self.checkpoint_path
        # is left alone, so a later run() of this Agent does not write
        # here.
        check_checkpoint_path(checkpoint_path)
        previous = data.get("owner")
        pending = [
            ToolCall(
                id=c["id"], name=c["name"], arguments=c.get("arguments", {})
            )
            for c in data.get("pending_calls", [])
        ]
        steps_used = int(data["steps_used"])
        pending_step = int(data.get("pending_step") or steps_used)
        allowance = extra_steps if extra_steps > 0 else self.max_steps
        # Usage accumulates across segments; older checkpoints have none.
        run = _RunState(
            messages=[Message.from_dict(d) for d in data["messages"]],
            trace=[TraceEvent.from_span(s) for s in data["trace"]],
            usage=Usage.from_dict(data.get("usage") or {}),
            opts=opts,
            owner=owner,
            checkpoint_path=str(checkpoint_path),
            adopted_run_ids={
                previous.get("run_id") if isinstance(previous, dict) else None
            },
        )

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

        # Calls that were gated when the checkpoint was written need an
        # explicit decision, whatever this process's registry says.
        # Checkpoints without the list treat every pending call as gated.
        gated = set(data.get("awaiting_approval", [c.id for c in pending]))
        gated |= {
            c.id
            for c in pending
            if (tool := self.registry.get(c.name)) is not None
            and tool.approval_required
        }
        if pending:
            missing = [c for c in pending if c.id in gated and c.id not in decisions]
            if missing:
                run.trace.append(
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
                stopped = self._stop(
                    run,
                    "awaiting_approval",
                    step=pending_step,
                    steps=pending_step,
                    detail=None,
                    pending=pending,
                    pending_step=pending_step,
                    gated=gated,
                    checkpoint=True,
                )
                yield RunEvent(
                    "approval_pending",
                    step=pending_step,
                    detail="approval decisions still missing",
                    data={"pending": [c.name for c in missing]},
                )
                yield stopped
                return

        # Claim before anything executes: resuming twice must not run
        # the pending calls twice.
        claim_checkpoint(checkpoint_path, data)
        if pending:
            # Explicit True for every gated call is guaranteed above;
            # False (or a decision for an ungated call) is honoured.
            yield from self._tool_turn(run, pending, pending_step, decisions)
            if run.checkpoint_error is not None:
                yield self._checkpoint_failed(run, pending_step)
                return

        yield from self._drive(
            run, start_step=steps_used + 1, max_steps=steps_used + allowance
        )

    def _drive(
        self, run: _RunState, *, start_step: int, max_steps: int
    ) -> Iterator[RunEvent]:
        """Run model/tool steps from ``start_step`` to ``max_steps``.

        Shared by fresh runs and resumes; appends to ``run.messages``
        and ``run.trace`` in place and always ends by yielding
        ``run_stopped``.
        """
        specs = self.registry.specs()
        step = start_step
        while step <= max_steps:
            stopped = self._budget_gate(run, step)
            if stopped is not None:
                yield stopped
                return

            view = yield from self._model_view(run, step)

            # --- model call (with bounded retry on transient errors) ---
            run.trace.append(
                TraceEvent("model_call", f"step {step}: calling model", step=step)
            )
            prompt_est = estimate_tokens(view)
            started = time.perf_counter()
            try:
                response = self._complete_with_retry(view, specs, step, run.trace)
            except Exception as exc:
                run.usage.model_calls += 1
                run.usage.prompt_tokens_est += prompt_est
                retries = len(self._pending_retry_events)
                yield from self._pending_retry_events
                self._pending_retry_events = []
                transient = self.is_transient_error(exc)
                how = (
                    f"after {retries} retr{'y' if retries == 1 else 'ies'}"
                    if transient
                    else "with a non-transient error (not retried)"
                )
                yield self._stop(
                    run,
                    "model_error",
                    step=step,
                    steps=step,
                    checkpoint=True,
                    checkpoint_steps=step - 1,
                    detail=f"step {step}: model failed {how}: "
                    f"{type(exc).__name__}: {exc}",
                    status="error",
                    stop_data={"transient": transient, "retries": retries},
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
                return
            duration = (time.perf_counter() - started) * 1000
            calls = self._unique_call_ids(run, step, list(response.tool_calls))
            assistant = Message(
                role="assistant", content=response.content, tool_calls=calls
            )
            run.usage.model_calls += 1
            run.usage.prompt_tokens_est += prompt_est
            run.usage.completion_tokens_est += estimate_tokens([assistant])
            yield from self._pending_retry_events
            self._pending_retry_events = []

            run.messages.append(assistant)
            yield RunEvent(
                "model_responded",
                step=step,
                detail=response.content[:200],
                data={"tool_calls": [c.name for c in calls]},
                duration_ms=round(duration, 2),
            )

            if not calls:
                again = yield from self._final_answer(
                    run, step, response.content, last_step=step >= max_steps
                )
                if again:
                    step += 1
                    continue
                return

            # --- approval pause (checkpoint mode, no callback) ---
            if self._needs_approval_pause(run, calls):
                names = [c.name for c in calls]
                run.trace.append(
                    TraceEvent(
                        "approval",
                        f"step {step}: pausing for approval decisions "
                        f"on: {', '.join(names)}",
                        {"pending": names},
                        step=step,
                        name="checkpoint",
                    )
                )
                stopped = self._stop(
                    run,
                    "awaiting_approval",
                    step=step,
                    steps=step,
                    detail=f"step {step}: awaiting approval; checkpoint written",
                    pending=calls,
                    pending_step=step,
                    checkpoint=True,
                )
                yield RunEvent(
                    "approval_pending",
                    step=step,
                    detail="awaiting approval decisions",
                    data={"pending": names},
                )
                yield stopped
                return

            # --- tool calls (results in request order) ---
            yield from self._tool_turn(run, calls, step)
            if run.checkpoint_error is not None:
                yield self._checkpoint_failed(run, step)
                return
            step += 1

        yield self._stop(
            run,
            "max_steps",
            step=max_steps,
            steps=max_steps,
            detail=f"max_steps ({max_steps}) reached without a final answer",
            checkpoint=True,
        )

    # -- pieces of one step --------------------------------------------------

    def _tool_turn(
        self,
        run: _RunState,
        calls: list[ToolCall],
        step: int,
        decisions: dict[str, bool] | None = None,
    ) -> Iterator[RunEvent]:
        """Run one turn's tool calls, record their messages, and add any
        usage they report (a delegated sub-agent's model calls and
        tokens) to the run's usage, so budgets see it."""
        for event, tool_msg in self._executor.run_calls(
            calls, step, run.trace, decisions=decisions
        ):
            if tool_msg is not None:
                run.messages.append(tool_msg)
            reported = event.data.get("usage")
            if isinstance(reported, dict):  # validated by the executor
                run.usage.add(Usage.from_dict(reported))
            yield event
        # Checkpoint mode: record that these calls ran, before anything
        # else can fail. A later model error, crash or interrupt then
        # leaves a checkpoint to resume from, and resuming it never
        # runs these calls again.
        if run.checkpoint_path is not None:
            run.stamp_duration()
            error = self._write_checkpoint(
                run,
                stop_reason="in_progress",
                steps_used=step,
                pending_step=None,
                pending_calls=[],
            )
            if error is None:
                run.progress_written = True
            else:
                run.checkpoint_error = error

    def _unique_call_ids(
        self, run: _RunState, step: int, calls: list[ToolCall]
    ) -> list[ToolCall]:
        """Give every call an id unused so far in this run."""
        seen = {
            c.id
            for m in run.messages
            if m.role == "assistant"
            for c in m.tool_calls
        }
        out: list[ToolCall] = []
        renamed: list[str] = []
        for call in calls:
            new_id = call.id
            if not isinstance(new_id, str) or not new_id or new_id in seen:
                base = new_id if isinstance(new_id, str) and new_id else "call"
                n = 1
                while f"{base}~{n}" in seen:
                    n += 1
                new_id = f"{base}~{n}"
                renamed.append(f"{call.id!r} -> {new_id!r}")
                call = ToolCall(id=new_id, name=call.name, arguments=call.arguments)
            seen.add(new_id)
            out.append(call)
        if renamed:
            run.trace.append(
                TraceEvent(
                    "tool_call_ids",
                    f"step {step}: missing or reused tool-call ids replaced: "
                    + ", ".join(renamed),
                    {"renamed": renamed},
                    step=step,
                    status="error",
                )
            )
        return out

    def _budget_gate(self, run: _RunState, step: int) -> RunEvent | None:
        """Stop before a model call once a token or time budget is spent.

        The first model call of the whole run always happens: with zero
        calls there is nothing to stop *from*. After that, once the
        running estimate has crossed the budget, the run stops instead
        of spending another call.
        """
        opts, usage = run.opts, run.usage
        if (
            opts.max_tokens_est is not None
            and usage.model_calls >= 1
            and usage.total_tokens_est >= opts.max_tokens_est
        ):
            kind = "tokens_est"
            detail = (
                f"step {step}: estimated token total "
                f"{usage.total_tokens_est} reached budget "
                f"{opts.max_tokens_est} before the model call; stopping"
            )
        elif (
            opts.max_duration_s is not None
            and run.elapsed_s() >= opts.max_duration_s
        ):
            kind = "duration_s"
            detail = (
                f"step {step}: wall-clock budget of {opts.max_duration_s}s "
                "elapsed before the model call; stopping"
            )
        else:
            return None
        return self._stop(
            run,
            "budget_exceeded",
            step=step,
            steps=step - 1,
            detail=detail,
            status="error",
            stop_data={"budget": kind},
            checkpoint=True,
        )

    def _model_view(
        self, run: _RunState, step: int
    ) -> Generator[RunEvent, None, list[Message]]:
        """What the model sees this step (the context policy hook).

        The policy shapes the model's *view* only. ``run.messages``
        stays the full history: grounding, dynamic enums, the checkpoint
        and RunResult.messages all read it.
        """
        if self.context_policy is None:
            return run.messages
        view, dropped = self.context_policy.apply(list(run.messages))
        if dropped:
            run.trace.append(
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
        return view

    def _final_answer(
        self, run: _RunState, step: int, content: str, *, last_step: bool = False
    ) -> Generator[RunEvent, None, bool]:
        """Check a final answer. Returns True when the model gets another
        turn (feedback was appended), False when the run has stopped.

        On the last step there is no turn left for a grounding rewrite:
        the answer is returned as is, with its (failing) report.
        """
        opts = run.opts
        parsed = None
        if opts.output_schema is not None:
            schema = opts.output_schema
            if opts.enum_bindings:
                schema = resolve_enum_bindings(
                    opts.output_schema, opts.enum_bindings, tool_corpus(run.messages)
                )
            parsed, errors = validate_output(content, schema)
            if errors:
                run.validation_failures += 1
                attempt = run.validation_failures
                run.trace.append(
                    TraceEvent(
                        "output_validation",
                        f"step {step}: final answer failed output "
                        f"validation: {'; '.join(errors)}",
                        {"errors": errors, "attempt": attempt},
                        step=step,
                        status="error",
                    )
                )
                yield RunEvent(
                    "output_validation_failed",
                    step=step,
                    detail="; ".join(errors),
                    data={"errors": errors, "attempt": attempt},
                )
                if attempt > self.output_validation_retries:
                    yield self._stop(
                        run,
                        "output_validation_failed",
                        step=step,
                        steps=step,
                        detail=f"step {step}: output validation failed "
                        f"{attempt} times; giving up",
                        status="error",
                        validation_errors=errors,
                    )
                    return False
                run.messages.append(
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
                return True

        if opts.grounding != "off" or opts.required_points is not None:
            feedback = yield from self._check_quality(run, step, content)
            if feedback is not None and not last_step:
                run.messages.append(Message(role="user", content=feedback))
                return True
            if feedback is not None:
                run.trace.append(
                    TraceEvent(
                        "grounding_check",
                        f"step {step}: no step left for a rewrite; the "
                        "answer is returned with its failing report",
                        {"rewrite_skipped": True},
                        step=step,
                        status="error",
                    )
                )

        yield self._stop(
            run,
            "final_answer",
            step=step,
            steps=step,
            detail=f"step {step}: model returned a final answer",
            answer=content,
            output=parsed,
        )
        return False

    def _check_quality(
        self, run: _RunState, step: int, content: str
    ) -> Generator[RunEvent, None, str | None]:
        """Grounding + coverage check of a final answer.

        Records the reports; returns the feedback to send back when the
        run should retry, or None.
        """
        opts = run.opts
        report: GroundingReport | None = None
        coverage: CoverageReport | None = None
        try:
            if opts.grounding != "off":
                report = check_grounding(
                    content,
                    tool_evidence(run.messages),
                    opts.grounding_config,
                    given=user_texts(run.messages),
                )
            if opts.required_points is not None:
                required = (
                    opts.required_points(tool_corpus(run.messages))
                    if callable(opts.required_points)
                    else opts.required_points
                )
                coverage = check_coverage(
                    content,
                    list(required),
                    (opts.grounding_config or GroundingConfig()).vocabulary,
                )
        except Exception as exc:
            # A failing caller-supplied hook (required_points callable,
            # grounding vocabulary) must not crash the run. The answer
            # is accepted unchecked, and the trace says so.
            detail = (
                f"answer quality check failed: {type(exc).__name__}: {exc}; "
                "the answer was not checked"
            )
            run.trace.append(
                TraceEvent(
                    "grounding_check",
                    f"step {step}: {detail}",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    step=step,
                    status="error",
                )
            )
            yield RunEvent(
                "grounding_checked",
                step=step,
                detail=detail,
                data={"error": f"{type(exc).__name__}: {exc}"},
            )
            return None
        if report is not None:
            run.grounding_report = report
        if coverage is not None:
            run.coverage_report = coverage
        quality = AnswerQualityReport(grounding=report, coverage=coverage)
        data: dict[str, Any] = {}
        detail_parts: list[str] = []
        if report is not None:
            data.update(report.to_dict())
            detail = (
                f"grounding check: {len(report.grounded)}/{report.total} "
                "claim(s) grounded"
            )
            if report.ungrounded:
                detail += "; ungrounded: " + ", ".join(
                    c.text for c in report.ungrounded
                )
            if report.unverified:
                detail += "; unverified: " + ", ".join(
                    c.text for c in report.unverified
                )
            detail_parts.append(detail)
        if coverage is not None:
            data["coverage"] = coverage.to_dict()
            detail = (
                f"coverage: {len(coverage.present)}/{coverage.total} "
                "required point(s) present"
            )
            if coverage.missing:
                detail += "; missing: " + ", ".join(coverage.missing)
            detail_parts.append(detail)
        has_problems = bool(
            (report is not None and report.ungrounded)
            or (coverage is not None and coverage.missing)
        )
        run.trace.append(
            TraceEvent(
                "grounding_check",
                f"step {step}: " + "; ".join(detail_parts),
                data,
                step=step,
                status="error" if has_problems else "ok",
            )
        )
        yield RunEvent(
            "grounding_checked",
            step=step,
            detail="; ".join(detail_parts),
            data=quality.to_dict(),
        )
        if not has_problems or opts.grounding != "retry" or run.grounding_retried:
            return None
        run.grounding_retried = True
        feedback_parts: list[str] = []
        if report is not None and report.ungrounded:
            feedback_parts.append(
                "Your previous answer contains claims that do not appear "
                "in the tool results: "
                + ", ".join(c.text for c in report.ungrounded)
                + ". Rewrite your answer using only facts from the tool "
                "results."
            )
        if coverage is not None and coverage.missing:
            feedback_parts.append(
                "You omitted: "
                + ", ".join(coverage.missing)
                + ". These items are in the tool results and a complete "
                "answer must cover every one of them. Include them, using "
                "the names exactly as the tools returned them — do not "
                "drop items to avoid mistakes."
            )
        return " ".join(feedback_parts)

    def _stop(
        self,
        run: _RunState,
        stop_reason: str,
        *,
        step: int,
        steps: int,
        detail: str | None,
        status: str = "ok",
        answer: str | None = None,
        output: Any = None,
        validation_errors: list[str] | None = None,
        pending: list[ToolCall] | None = None,
        pending_step: int | None = None,
        stop_data: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        checkpoint: bool = False,
        checkpoint_steps: int | None = None,
        gated: set[str] | None = None,
    ) -> RunEvent:
        """End the run: record the stop, build the result, and (for
        resumable stops) write the checkpoint. Returns ``run_stopped``.

        ``detail=None`` records no "stop" trace span (used when a resume
        pauses again before doing anything).
        """
        run.stamp_duration()
        if detail is not None:
            data: dict[str, Any] = {"stop_reason": stop_reason, **(stop_data or {})}
            if stop_reason == "budget_exceeded":
                data["usage"] = run.usage.to_dict()
            run.trace.append(
                TraceEvent(
                    "stop",
                    detail,
                    data,
                    step=step,
                    duration_ms=duration_ms,
                    status=status,
                )
            )
        if checkpoint:
            error = self._write_checkpoint(
                run,
                stop_reason=stop_reason,
                steps_used=steps if checkpoint_steps is None else checkpoint_steps,
                pending_step=pending_step,
                pending_calls=list(pending or []),
                gated=gated,
            )
            if error is not None:
                run.trace.append(
                    TraceEvent(
                        "checkpoint_error",
                        f"step {step}: the {stop_reason} checkpoint could not "
                        f"be written: {error}",
                        {"stop_reason": stop_reason, "error": error},
                        step=step,
                        status="error",
                    )
                )
                stop_reason = "checkpoint_error"
        elif (
            run.progress_written
            and run.checkpoint_path is not None
            and stop_reason != "checkpoint_error"
        ):
            # The run is over; its in-progress checkpoint must not be
            # resumed into a second run. Only a checkpoint this run
            # wrote is removed.
            self._remove_own_checkpoint(run)
        result = RunResult(
            answer=answer,
            stop_reason=stop_reason,
            messages=run.messages,
            trace=run.trace,
            steps=steps,
            pending_calls=list(pending or []),
            validation_errors=list(validation_errors or []),
            output=output,
            grounding_report=run.grounding_report,
            coverage_report=run.coverage_report,
            usage=run.usage,
            stale_checkpoint=run.stale_checkpoint,
        )
        return RunEvent(
            "run_stopped",
            step=step,
            detail=stop_reason,
            data={"stop_reason": stop_reason},
            result=result,
        )

    def _needs_approval_pause(self, run: _RunState, calls: list[ToolCall]) -> bool:
        """True when this turn must pause for out-of-band approval.

        Pausing only happens in checkpoint mode (``checkpoint_path``
        set) with no synchronous callback; otherwise the approval gate
        decides inline (callback) or denies (neither configured).
        """
        if run.checkpoint_path is None or self.approval_callback is not None:
            return False
        return any(
            (tool := self.registry.get(c.name)) is not None
            and tool.approval_required
            for c in calls
        )

    def _write_checkpoint(
        self,
        run: _RunState,
        *,
        stop_reason: str,
        steps_used: int,
        pending_step: int | None,
        pending_calls: list[ToolCall],
        gated: set[str] | None = None,
    ) -> str | None:
        """Serialize the full run state to ``run.checkpoint_path``;
        returns an error text if it could not be written.

        No-op when checkpointing is not configured. A file at the path
        that this run (or the run it resumed) did not write is never
        replaced, unless ``overwrite_checkpoint`` is set: the write
        fails instead. The format is plain
        JSON: messages and trace spans use the same dict shapes as
        :meth:`Message.to_dict` and :meth:`TraceEvent.to_span`, so a
        checkpoint round-trips exactly. The usage block is additive:
        checkpoints written before it existed simply lack the key, and
        resuming one starts the accounting from zero.
        """
        if run.checkpoint_path is None:
            return None
        if not self.overwrite_checkpoint:
            refusal = overwrite_refusal(
                run.checkpoint_path, {run.owner["run_id"]} | run.adopted_run_ids
            )
            if refusal is not None:
                return refusal
        messages, trace, usage = run.messages, run.trace, run.usage
        payload: dict[str, Any] = {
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
            "usage": usage.to_dict(),
            "owner": run.owner,
        }
        if pending_calls:
            # Which pending calls need an explicit approval on resume:
            # those gated now, plus any already gated before (a pause
            # rewritten by a resume keeps its gated calls gated).
            ids = {
                c.id
                for c in pending_calls
                if (tool := self.registry.get(c.name)) is not None
                and tool.approval_required
            } | (gated or set())
            payload["awaiting_approval"] = [
                c.id for c in pending_calls if c.id in ids
            ]
        try:
            write_checkpoint_file(run.checkpoint_path, payload)
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        return None

    def _remove_own_checkpoint(self, run: _RunState) -> None:
        """Delete the checkpoint at ``run.checkpoint_path`` if this run
        wrote it (its owner's run id matches); leave anything else alone."""
        assert run.checkpoint_path is not None
        try:
            with open(run.checkpoint_path, encoding="utf-8") as fh:
                on_disk = json.load(fh)
            if (on_disk.get("owner") or {}).get("run_id") == run.owner["run_id"]:
                os.unlink(run.checkpoint_path)
        except (OSError, ValueError, AttributeError):
            pass

    def _checkpoint_failed(self, run: _RunState, step: int) -> RunEvent:
        """Stop because the state after a tool turn could not be saved:
        continuing would run more tool calls that a later resume could
        not know about.

        The checkpoint this run wrote before that turn is now stale: it
        predates calls that already ran, and once this process is gone
        its owner check no longer protects it, so resuming it would run
        them again. It is renamed out of the way; the result says where
        it went (``RunResult.stale_checkpoint``)."""
        error = run.checkpoint_error
        run.trace.append(
            TraceEvent(
                "checkpoint_error",
                f"step {step}: checkpoint could not be written: {error}",
                {"error": error},
                step=step,
                status="error",
            )
        )
        if run.checkpoint_path is not None:
            where, move_error = set_aside_stale(
                run.checkpoint_path, run.owner["run_id"]
            )
            if where is not None:
                run.stale_checkpoint = str(where)
                if move_error is None:
                    text = (
                        f"step {step}: the previous checkpoint predates this "
                        f"turn's calls; set aside as {where.name} so it "
                        "cannot be resumed by accident"
                    )
                else:
                    text = (
                        f"step {step}: the previous checkpoint predates this "
                        f"turn's calls and could not be set aside "
                        f"({move_error}); do not resume {where}: it would "
                        "run this turn's calls again"
                    )
                run.trace.append(
                    TraceEvent(
                        "checkpoint_error",
                        text,
                        {"stale_checkpoint": str(where), "error": move_error},
                        step=step,
                        status="error",
                    )
                )
        return self._stop(
            run,
            "checkpoint_error",
            step=step,
            steps=step,
            detail=f"step {step}: stopped, the checkpoint could not be "
            f"written ({error})",
            status="error",
        )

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
            except Exception as exc:
                attempt += 1
                if attempt > self.model_retries or not self.is_transient_error(exc):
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


def _collect(
    events: Iterator[RunEvent], on_event: Callable[[RunEvent], None] | None
) -> RunResult:
    """Drain an event stream and return the result of ``run_stopped``."""
    result: RunResult | None = None
    for event in events:
        if on_event is not None:
            on_event(event)
        if event.result is not None:
            result = event.result
    assert result is not None  # every stream ends with run_stopped
    return result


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
    "RunOptions",
    "RunResult",
    "TokenBudgetContextPolicy",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "TraceEvent",
    "Usage",
    "estimate_tokens",
    "format_trace",
    "is_transient_model_error",
    "load_checkpoint",
    "validate_checkpoint",
    "trace_to_json",
]
