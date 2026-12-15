# The runtime in detail

The loop lives in `src/handwritten_agent_runtime/runtime.py`; tool
execution in `execution.py`; checkpoints in `checkpoint.py`. Every
section names the tests that back it.

## The core loop

- **Tools from type hints.** `@registry.tool` builds a JSON-schema-style
  spec from the signature and docstring; arguments are validated
  (missing, unknown, wrong type) before the tool runs. `read_only`,
  `approval_required` and a per-tool `timeout_s` are declared on the
  decorator. Registering a second tool under an existing name raises
  instead of silently replacing it.
- **Errors are messages.** Validation errors, exceptions (any
  `BaseException` a tool raises on its thread, `SystemExit` included),
  results that cannot be serialized, invalid reported usage, timeouts
  and approval denials come back to the model as tool messages with
  `is_error=True`, so the model can react and the run continues. Tests:
  `tests/test_tool_failures.py`.
- **Stopping is a state.** A run ends with a `stop_reason`:
  `final_answer`, `max_steps`, `model_error`, `awaiting_approval`,
  `output_validation_failed`, `budget_exceeded` or `checkpoint_error`
  (see below). Invalid *input* to
  `resume()` (a malformed or already-resumed checkpoint, unknown
  approval keys) raises before the run starts.
- **Call ids are unique.** Approval decisions and tool results are
  keyed by call id, so a missing id, or one that repeats an earlier id
  in the run, is renamed (`<id>~<n>`) before the call is recorded, and
  the trace notes it.
- **Per-run options.** `run()`, `resume()` and their streaming twins
  take the same options: `output_schema`, `grounding`,
  `grounding_config`, `enum_bindings`, `required_points`,
  `max_tokens_est`, `max_duration_s`. Pass them as keywords or as a
  `RunOptions` object (`options=`); keywords override its fields, and a
  misspelled one raises `TypeError`. Tests: `tests/test_run_options.py`.
- **Events.** `run_events()` yields `run_started`, `model_responded`,
  `model_retry`, `tool_started`, `tool_finished`, `tool_failed`,
  `approval_*`, `grounding_checked`, `run_stopped`, ...; `run()` is
  built on it. Every step is also a trace span
  (`step / kind / name / duration_ms / status`);
  `RunResult.trace_json()` exports them.

## Tool concurrency

`Agent(tool_concurrency=...)` decides which calls of one model turn
overlap:

- `"read_only"` (default): consecutive calls to `read_only` tools run
  concurrently; every other call runs alone, in request order.
- `"all"`: the whole turn runs concurrently.
- `"none"`: strictly one call at a time.

Results always come back in request order. A timed-out call cannot be
stopped (see below), so while a timed-out call to a tool that is not
`read_only` is still running, every new call to such a tool is refused
with an explanation, in the same turn and in later ones, until it
finishes. With `"read_only"` or `"none"`, two calls to non-read-only
tools of one `Agent` therefore never run at the same time. Reads are
not refused and may observe an abandoned write half-done; `"all"` gives
no such guarantee. Tests: `tests/test_tool_concurrency.py`.

## Tool timeouts (honest about what they can do)

Python cannot kill a thread. Each tool call runs on its own **daemon**
thread and is awaited for the tool's `timeout_s` (default: the agent's
`tool_timeout_s`, 10s). On timeout the model is told that the call
**was not cancelled, may still be running, and its side effects may
still happen**. An identical retry (same tool, same arguments) of a
tool that is not `read_only` is refused for the lifetime of that
`Agent`, together with the original call's late outcome when it is
known. Daemon threads do not keep the interpreter alive at exit, which
also means a call still running at exit is killed mid-operation. Tests:
`tests/test_tool_timeout.py`.

## Model errors

A model call that raises is retried (`model_retries`, default 2, with
exponential backoff from `retry_backoff_s`) only if the error is
transient. `is_transient_model_error` is the default classifier: an
exception's own `transient` attribute when it has one
(`TransientModelError` says yes, `ReplayMismatchError` says no); HTTP
408, 425, 429, 500, 502, 503 and 504; connection errors and timeouts.
Anything else (a 400, a 401, a bug in the adapter) stops the run as
`model_error` at once. `Agent(is_transient_error=...)` takes your own
classifier. Each retry is a `model_retry` event and trace span, also
when the retries run out, and the `model_error` stop says how many
retries were made and whether the error was transient. With a
checkpoint path, a `model_error` stop writes a checkpoint to resume
from. Tests: `tests/test_model_errors.py`.

## Context policy

`TokenBudgetContextPolicy` (budget in characters/4, a rough estimate)
pins system messages and the first user message (the task), then keeps
a **contiguous** most-recent tail. An assistant tool-call message and
its tool results are kept or dropped together. The newest unit is
always kept, so the budget is a target, not a hard limit. The policy
only shapes the model's view: the run's own history is not trimmed,
and grounding, dynamic enums, checkpoints and `RunResult.messages` all
see everything. Tests: `tests/test_context_policy.py`.

## Approval, checkpoints and resume

Approval: a tool marked `approval_required` runs only with consent. A
callback decides synchronously (default deny, also when it raises);
without a callback but with a checkpoint path the run pauses; with
neither, approval-required calls are denied. A denial is an error
message the model sees.

With `checkpoint_path` set and no approval callback, a run that reaches
an approval-required tool **pauses**: it stops as `awaiting_approval`
and writes its full state (messages, trace, pending calls, usage) as
JSON. `Agent.resume(path, approval_decisions={call_id: True | False})`
continues it from a fresh `Agent`, in the same or another process.

- Decisions are keyed by **call id only**. Keys that are not ids of
  pending calls raise `ValueError`, so a name-keyed or stale decisions
  dict cannot approve calls nobody looked at. `OllamaModel` assigns a
  random id per call for the same reason.
- **A gated call never runs silently.** The checkpoint lists the
  pending calls that were approval-gated when it was written
  (`awaiting_approval`; a checkpoint without the list counts every
  pending call as gated). Each runs only with an explicit `True`,
  whatever the resuming process's registry says: with `pay` registered
  without `approval_required` and no decision, the run pauses again and
  `pay` does not run.
- **Every `False` is honoured**, also for a call whose tool does not
  require approval; the model is told the approver denied it.
- **A checkpoint resumes once.** Before any pending call runs, the
  file is claimed by renaming it to
  `<name>.consumed-<UTC time>-<random>` (`os.replace`, atomic). Of two
  racing resumes exactly one wins; the other, and any later resume of
  the same path, raises `CheckpointError`. If the file was rewritten
  between loading and claiming, the claim is refused. Every claim gets
  a new name, so consumed copies are kept as an audit trail and never
  overwritten; delete them when you no longer need them.
- **Checkpoints after every tool turn.** A checkpointed run writes an
  `in_progress` checkpoint after every tool turn (the resumed calls
  included: nothing pending, results recorded), and a `model_error`
  checkpoint when the model fails. If the model goes down, or the
  process is interrupted, after a tool turn, resuming continues with
  the model and does not run that turn's calls again. Pauses,
  `max_steps` and budget stops write a checkpoint too (resume with more
  allowance); a run that ends (final answer, failed output validation)
  removes its checkpoint, but only one it wrote itself.
- **An in-progress checkpoint belongs to its run.** Every checkpoint
  records its owner (host, pid, run id). Resuming an `in_progress`
  checkpoint is refused while its owner is alive: a run in this process
  that has not finished, or a live pid on this host. It is also refused
  when liveness cannot be checked (another host, no owner recorded,
  Windows) unless you pass `resume(..., force=True)`. A pid reused by an
  unrelated process reads as alive; `force=True` overrides that too.
  Paused, `max_steps`, budget and `model_error` checkpoints are written
  when the run stops, so they need no owner check.
- **A run never overwrites another run's checkpoint.** `run()` raises
  `CheckpointError` before anything runs when `checkpoint_path`
  already holds a checkpoint (a paused run waiting for approval would
  lose its pending calls, and the new run would later delete the
  file). Every checkpoint write checks again and only replaces a
  checkpoint this run wrote, or the one it resumed; anything else makes
  the write fail as `checkpoint_error`. Resume or delete the old
  checkpoint, use another path, or create the Agent with
  `overwrite_checkpoint=True` to replace it deliberately. This also
  applies to the same `Agent`: a second `run()` on a path where an
  earlier run stopped (for example at `max_steps`) is refused, because
  that checkpoint belongs to the earlier run.
- **What is not guaranteed.** A crash *during* a tool turn leaves the
  previous checkpoint: resuming it re-runs the model from before that
  turn, and the model may request (and run) the same calls again.
  Exactly-once holds for calls whose turn completed, not for an
  interrupted turn.
- **Checkpoint paths are checked early.** The constructor raises
  `ValueError` if the checkpoint path is not writable, or if it holds a
  file that is not a checkpoint (it would be overwritten). `resume()`
  checks the path it resumes the same way before claiming it, and
  writes its later checkpoints there without changing the Agent's own
  `checkpoint_path`: a later `run()` of that Agent does not write into
  the resumed run's file. A write that
  still fails mid-run (disk full, permissions changed) stops the run as
  `checkpoint_error`, with a `checkpoint_error` trace event, instead of
  raising after the tool ran. After a tool turn, the run stops before
  the next model call, so no tool runs that a resume would not know
  about. The checkpoint the run wrote before that turn is then stale:
  it predates calls that already ran, and once the run is over its
  owner check no longer protects it, so resuming it would run them
  again. It is therefore renamed to `<name>.stale-<UTC time>-<random>`;
  `RunResult.stale_checkpoint` holds the new path, and resuming the
  original path raises `CheckpointError` naming it. Resume the stale
  copy by that path only if running that turn's calls again is
  acceptable. If the rename fails too, `stale_checkpoint` is the
  checkpoint path itself and a `checkpoint_error` trace event says not
  to resume it. A failed stop checkpoint (pause, `max_steps`, budget,
  `model_error`) is different: no call ran after the last checkpoint,
  which stays valid. A failed pause checkpoint stops as
  `checkpoint_error` with the pending calls in
  `RunResult.pending_calls`.
- Checkpoints are **validated on load** (`CheckpointError`): version,
  types, roles, usage counters, and that every pending call is an
  unanswered tool call of the final assistant message exactly as the
  model requested it.
- Checkpoints are **written atomically** (temp file, fsync,
  `os.replace`).

Limit: a checkpoint is a plain JSON file. Validation checks its shape,
not who wrote it; anyone who can edit it can change the arguments of a
pending call before it is approved. Keep checkpoints where only the
approver can write.

Tests: `tests/test_checkpoint.py`, `tests/test_checkpoint_safety.py`,
`tests/test_resume_once.py`, `tests/test_checkpoint_ownership.py`.

## Usage and budgets

Every run accumulates `RunResult.usage`: model calls, **estimated**
prompt/completion tokens (characters/4, not a tokenizer and not
billing data) and wall-clock time; checkpoints carry it across resumes.
`run(..., max_tokens_est=N)` stops as `budget_exceeded` before the next
model call once the estimate reaches N (the first model call always
runs). `max_duration_s` is the wall-clock counterpart; neither
interrupts an in-flight model or tool call.

Usage reported by a tool that runs models itself (the sub-agent
delegate tool, via `trace_data["usage"]` or an exception's `.usage`) is
added to the parent's usage, so a child's tokens count against the
parent's budget. It is validated first: only the three counters, each
a non-negative integer. A result with invalid usage becomes an error
message; on an exception the invalid usage is ignored and the message
says so. A tool can therefore neither crash the loop nor lower the
budget. Tests: `tests/test_usage.py`, `tests/test_patterns.py`.

## Execution patterns (`patterns.py`)

- **Plan-and-Execute** (`PlanExecutor`): a planning call returns a JSON
  plan; each step runs as a sub-run with a fresh context (task,
  accumulated results, that step); one failed step triggers exactly one
  replan; a synthesis call writes the answer. If a step still fails,
  the result is synthesized from partial results and reported as
  `step_failed`.
- **Evaluator-Optimizer** (`EvaluatorOptimizer`): generate, score with an
  evaluator call returning JSON `{score, feedback}`, regenerate with the
  feedback below the threshold. Unparseable evaluator output counts as
  score 0; on exhaustion the best candidate and its score are returned.
- **Sub-agent delegation** (`make_delegate_tool`): a `delegate_task`
  tool whose child run has an isolated context (none of the parent's
  messages) and a restricted tool subset; only the final answer returns.
  The delegate tool has its own `timeout_s` (default 300s), and the
  child receives the same value as its wall-clock budget, so a child the
  parent stopped waiting for stops at its next step instead of running
  on. The child's usage is reported back (also when it fails, via
  `DelegationError.usage`) and counted in the parent's. Limit: a child
  abandoned by the parent's timeout is not counted, because its usage
  is not known yet. This is tool-level delegation, not an
  agent-to-agent handoff protocol.

## Structured output

`run(..., output_schema=...)` validates the final answer as JSON
against the schema subset in `validation.py` and feeds errors back (2
retries by default); then the run stops as `output_validation_failed`.
A string field may use a *dynamic enum* (`enum_from` +
`enum_bindings`): its allowed values come from this run's tool results.
Tests: `tests/test_validation.py`.
