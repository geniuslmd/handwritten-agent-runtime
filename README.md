# handwritten-agent-runtime

[日本語版 README](README.ja.md)

A minimal agent runtime in Python with **no agent framework and no
third-party dependencies**. "Hand-written" means exactly that: the
loop, the tool registry, the MCP client, checkpoints, the eval harness
and the model adapters are implemented directly in this package,
against the model APIs (HTTP + JSON) and the MCP wire protocol, using
only the standard library. On top of the classic ReAct loop it
implements the harness pieces that current frameworks treat as
standard (parallel tool calls, a streaming event API, human-in-the-loop
approval, checkpoint/resume, context management, guardrails,
structured output, an MCP client, execution patterns, an eval harness
with a regression gate) plus a set of anti-hallucination checks.

It is a learning and portfolio project, not a replacement for a
production framework. Its claims are meant to be checkable: each one
below points at the code or tests that back it, and the limits are
written down next to the features.

## Why write it by hand

Prebuilt agent APIs move fast. The author found, for example, that
LangGraph's `create_react_agent(messages_modifier=...)` no longer works
on the current release. Convenient abstractions put the cost of
keeping up on you. So the core loop is written out here, in full,
where every behaviour can be read and tested.

## Quickstart

<!-- quickstart -->
```python
from handwritten_agent_runtime import Agent, ScriptedModel, ToolRegistry

registry = ToolRegistry()

@registry.tool(read_only=True)
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

# A scripted stand-in for a model; use OllamaModel() for a live one.
model = ScriptedModel([
    {"tool_calls": [{"name": "add", "arguments": {"a": 19, "b": 23}}]},
    "19 + 23 = 42.",
])
result = Agent(model=model, registry=registry).run("What is 19 + 23?")
print(result.answer)  # 19 + 23 = 42.
print(result.stop_reason)  # final_answer
```

The tool really runs: the model only asks for `add(19, 23)`, and the
runtime validates the arguments, calls the function and sends the
result back. `tests/test_readme_quickstart.py` executes this block
from both READMEs and checks the printed lines.

## Install and run

```bash
python -m venv .venv && .venv/bin/pip install ".[dev]"   # or -e for development

.venv/bin/handwritten-agent                    # deterministic scripted demo, prints the trace
.venv/bin/handwritten-agent --approval-demo    # approval hook demo (y/n on stdin)
.venv/bin/handwritten-agent --ollama "What is 12 * (3 + 4)?"   # against a local Ollama
.venv/bin/python -m pytest -q                  # tests (no network, no LLM)
.venv/bin/ruff check . && .venv/bin/mypy       # lint and type check (as in CI)
.venv/bin/handwritten-agent-eval --runs 10     # live eval (needs `ollama serve`), run from the repo root
.venv/bin/python examples/file_research.py     # jailed file-research example (scripted)
TRAVEL_MCP_PROJECT_DIR=/path/to/langgraph-mcp-travel-agent \
  .venv/bin/python examples/travel_agent.py    # drives another project's MCP servers (needs Ollama)
```

`TRAVEL_MCP_PROJECT_DIR` is the path to a checkout of the separate
langgraph-mcp-travel-agent project, with its dependencies installed in
its own `.venv`; the travel example launches that project's two MCP
servers with that interpreter. The optional live MCP test uses the
same variable and is skipped without it.

Requires Python 3.11+. CI runs ruff, mypy (on `src/`) and the tests on
3.11, 3.12 and 3.13 against a non-editable install, so the tests
exercise the installed package, and then runs the eval gate against
scripted replay cassettes (see "Eval harness").

## Layout

```
src/handwritten_agent_runtime/
  runtime.py         the loop: Agent, RunOptions, RunResult, retries, budgets
  execution.py       tool execution: threads, timeouts, approval, concurrency
  registry.py        Tool, ToolRegistry: schemas from type hints, argument validation
  messages.py        Message, ToolCall, ModelResponse, the Model protocol
  checkpoint.py      checkpoint validation, atomic writes, resume-once claim
  context.py         context policies (what the model sees on each call)
  trace.py           trace spans and run events
  models.py          ScriptedModel, OllamaModel (urllib), RecordingModel / ReplayModel
  tools.py           calculator (AST whitelist, no eval), unit_convert, kb_search
  workspace_tools.py list_dir / read_file / write_file / search_files jailed to a directory
  mcp_client.py      MCP client (JSON-RPC 2.0 over stdio, no SDK)
  patterns.py        plan-and-execute, evaluator-optimizer, sub-agent delegation
  validation.py      schema-lite validator for structured output, dynamic enums
  grounding.py       grounding (precision) and coverage (recall) checks, vocabularies
  grounding_rail.py  example vocabulary plugin: Japanese rail-line names
  harness.py         eval harness: tasks as data, graders, baseline gate, replay
  cli.py             demo CLI
eval/                tasks, scripted replay cassettes and baseline, results, archive
tests/               pytest suite
```

## The core loop

- **Standard library only.** No `langchain`, `langgraph`, `openai`,
  `pydantic` or MCP SDK. The dev dependencies are pytest, ruff and
  mypy. A test (`tests/test_stdlib_only.py`) parses every module's
  imports and fails on anything outside `sys.stdlib_module_names`.
- **Tools from type hints.** `@registry.tool` builds a JSON-schema-style
  spec from the signature and docstring; arguments are validated
  (missing, unknown, wrong type) before the tool runs. `read_only`,
  `approval_required` and a per-tool `timeout_s` are declared on the
  decorator. Tool names are unique: registering a second tool under an
  existing name raises instead of silently replacing it.
- **Errors are messages.** Validation errors, exceptions (any
  `BaseException` a tool raises on its thread, `SystemExit` included),
  results that cannot be serialized, timeouts and approval denials come
  back to the model as tool messages with `is_error=True`, so the model
  can react and the run continues. Tests: `tests/test_tool_failures.py`.
- **Stopping is a state.** A run ends with a `stop_reason`:
  `final_answer`, `max_steps`, `model_error`, `awaiting_approval`,
  `output_validation_failed` or `budget_exceeded`. Invalid *input* to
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

## Harness features

| Feature | Idea taken from | What it does here |
|---|---|---|
| Parallel tool calls | smolagents, OpenAI Agents SDK | Calls from one turn may run concurrently (see "Tool concurrency"); results return in request order. |
| Event stream | Agents SDK `run_streamed`, LangGraph stream modes | `run_events()` yields `run_started`, `model_responded`, `model_retry`, `tool_started`, `tool_finished`, `tool_failed`, `approval_*`, `run_stopped`, ...; `run()` is built on it. |
| Tool approval (HITL) | Agents SDK, LangGraph interrupts | `approval_required` tools need a callback's consent; **the default is deny**. A denial is an error message the model sees. |
| Checkpoint / resume | LangGraph checkpointer, Agents SDK sessions | See below. |
| Context management | Pydantic AI context management | A policy hook shapes what the model sees on each call (see below). |
| Guardrails | Pydantic AI tool output limits | Oversized tool results are truncated with a marker; transient model errors are retried with bounded exponential backoff (see "Model errors"). |
| Structured trace | Agents SDK tracing, OpenTelemetry spans | Every step is a span (`step / kind / name / duration_ms / status`); `RunResult.trace_json()` exports them. |
| MCP client | MCP Python SDK | JSON-RPC over stdio without an SDK; discovered tools join the registry under safe defaults (see below). |
| Structured output | Pydantic AI typed output | `run(..., output_schema=...)` validates the final answer against a schema subset and feeds errors back (2 retries by default). |

### Tool concurrency

`Agent(tool_concurrency=...)` decides which calls of one model turn
overlap:

- `"read_only"` (default): consecutive calls to `read_only` tools run
  concurrently; every other call runs alone, in request order, so two
  writes (or a write and a read) never overlap.
- `"all"`: the whole turn runs concurrently.
- `"none"`: strictly one call at a time.

Tests: `tests/test_tool_concurrency.py`.

### Tool timeouts (honest about what they can do)

Python cannot kill a thread. Each tool call runs on its own **daemon**
thread and is awaited for the tool's `timeout_s` (default: the agent's
`tool_timeout_s`, 10s). On timeout the model is told that the call
**was not cancelled, may still be running, and its side effects may
still happen**. The runtime remembers the call; an identical retry
(same tool, same arguments) of a tool that is not `read_only` is
refused for the lifetime of that `Agent`, together with the original
call's late outcome when it is known. Daemon threads do not keep the
interpreter alive at exit, which also means a call still running at
exit is killed mid-operation. Tests: `tests/test_tool_timeout.py`.

### Model errors

A model call that raises is retried (`model_retries`, default 2, with
exponential backoff from `retry_backoff_s`) only if the error is
transient. `is_transient_model_error` is the default classifier: an
exception's own `transient` attribute when it has one
(`TransientModelError` says yes, `ReplayMismatchError` says no); HTTP
408, 425, 429, 500, 502, 503 and 504; connection errors and timeouts.
Anything else (a 400, a 401, a bug in the adapter) stops the run as
`model_error` immediately instead of being retried. Pass
`Agent(is_transient_error=...)` to use your own classifier. Each retry
is a `model_retry` event and trace span, also when the retries run out,
and the `model_error` stop says how many retries were made and whether
the error was transient. Tests: `tests/test_model_errors.py`.

### Context policy

`TokenBudgetContextPolicy` (budget in characters/4, a rough estimate)
pins system messages and the first user message (the task), then keeps
a **contiguous** most-recent tail. An assistant tool-call message and
its tool results are kept or dropped together, so no call loses its
result. The newest unit is always kept, so the budget is a target, not
a hard limit. The policy only shapes the model's view: the run's own
history is not trimmed, and grounding, dynamic enums, checkpoints and
`RunResult.messages` all see everything. Tests:
`tests/test_context_policy.py`.

### Checkpoint, pause and resume

With `checkpoint_path` set and no approval callback, a run that reaches
an approval-required tool **pauses**: it stops as `awaiting_approval`
and writes its full state (messages, trace, pending calls, usage) as
JSON. `Agent.resume(path, approval_decisions={call_id: True | False})`
continues it from a fresh `Agent`, in the same or another process.
Runs stopped by `max_steps` or a budget also checkpoint and can be
resumed with more allowance.

- Decisions are keyed by **call id only**. Keys that are not ids of
  pending calls raise `ValueError`, so a name-keyed or stale decisions
  dict cannot approve calls nobody looked at. `OllamaModel` assigns a
  random id per call for the same reason.
- **Every `False` is honoured.** A decision of `False` for any pending
  call denies it, also for a call whose tool does not require approval;
  the model is told the approver denied it.
- **A checkpoint resumes once.** Before any pending call runs, the
  file is claimed by renaming it to `<name>.consumed` (`os.replace`,
  atomic). Of two racing resumes exactly one wins; the other, and any
  later resume of the same path, raises `CheckpointError`, so approved
  calls cannot run twice. If the file was rewritten between loading and
  claiming, the claim is refused. Tests: `tests/test_resume_once.py`.
- Checkpoints are **validated on load** (`CheckpointError`): version,
  types, roles, and that every pending call is an unanswered tool call
  of the final assistant message exactly as the model requested it.
- Checkpoints are **written atomically** (temp file, fsync,
  `os.replace`).

Approval semantics: a callback decides synchronously (default deny);
without a callback but with a checkpoint path the run pauses; with
neither, approval-required calls are denied. Tests:
`tests/test_checkpoint.py`, `tests/test_checkpoint_safety.py`.

Limit: a checkpoint is a plain JSON file. Validation checks its shape,
not who wrote it; anyone who can edit it can change the arguments of a
pending call before it is approved. Keep checkpoints where only the
approver can write.

### Usage and budgets

Every run accumulates `RunResult.usage`: model calls, **estimated**
prompt/completion tokens (characters/4, not a tokenizer and not
billing data) and wall-clock time; checkpoints carry it across resumes.
Usage reported by a tool that runs models itself (the sub-agent
delegate tool) is added to the parent's usage, so a child's tokens
count against the parent's budget. `run(..., max_tokens_est=N)` stops
as `budget_exceeded` before the next model call once the estimate
reaches N (the first model call always runs). `max_duration_s` is the
wall-clock counterpart; neither interrupts an in-flight model or tool
call. Tests: `tests/test_usage.py`, `tests/test_patterns.py`.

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
  The delegate tool has its own `timeout_s` (default 300s) instead of
  the parent's per-call tool timeout, and the child receives the same
  value as its wall-clock budget, so a child the parent stopped waiting
  for stops at its next step instead of running on. The child's usage
  is reported back (also when it fails, via `DelegationError.usage`) and
  counted in the parent's. Limit: a child abandoned by the parent's
  timeout is not counted, because its usage is not known yet. This is
  tool-level delegation, not an agent-to-agent handoff protocol.

## Anti-hallucination checks

Small models can call their tools correctly and still invent details
while summarizing (a rail line or fare no tool returned; see
`eval/results.md`). Four mechanisms, from both the precision and the
recall side:

1. **Dynamic enums** (`validation.py`, `enum_from`): a string field's
   allowed values are bound to values that actually appeared in this
   run's tool results, e.g. a route's line names. An invented value
   fails validation and goes through the normal correction loop.
2. **Grounding** (`grounding.py`, `run(..., grounding="warn" | "retry")`):
   verifiable claims are extracted from the final answer and checked
   against the run's tool results. `warn` records a report; `retry`
   feeds ungrounded claims back for one rewrite (skipped when the run
   has no step left for it; the trace says so). What counts as a claim
   comes from a **vocabulary**. The default, `GENERIC`, has quantity
   kinds for currencies (JPY, USD, EUR, GBP), durations, distances and
   masses, with English and Japanese unit spellings; domains add their
   own kinds as plugins (`Vocabulary.extended(...)`, see
   `grounding_rail.py`, which adds Japanese and English rail-line names
   for the travel example). A number claim is grounded only if a tool
   number
   - rounds to it at the precision the claim is written with ("3.11"
     and "3.1" for 3.10686, not "3.12");
   - has the same unit or a JSON key of that kind, or no unit (a
     calculator result); dates, clock times and other units ("980 m")
     are never evidence;
   - comes from a successful tool result and is not an echo of the
     model's own arguments to that call. Error messages are not
     evidence.

   **Calculator laundering.** A unit-less number computed by a tool
   from numeric inputs (`calculator("2000+40")` -> 2040) grounds a
   claim only if every input number is itself known, from another tool
   result or from a user message. A calculator vouches for arithmetic,
   not for premises: a model cannot make up 2000 and 40, add them, and
   have "2040 JPY" counted as grounded. Claims whose only support fails
   this rule, or an echo, are reported as **unverified**.

   In the rail plugin, English line names are checked through an alias
   map (`"Meguro Line" -> "目黒線"`); names without an alias are also
   **unverified**. Unverified claims are excluded from the grounding
   rate: unknown is counted neither as right nor as wrong. Tests:
   `tests/test_grounding.py`, `tests/test_grounding_evidence.py`,
   `tests/test_grounding_vocabulary.py`, `tests/test_answer_quality.py`.
3. **Coverage** (`check_coverage`, `run(..., required_points=...)`):
   grounding measures precision, so a model can "pass" by deleting
   whatever it cannot get right (observed: two lines silently dropped).
   Required points (a list, or a callable deriving them from tool
   results) that the answer omits are reported, and fed back in `retry`
   mode together with the ungrounded claims. `RunResult.answer_quality`
   combines both. If a caller's `required_points` callable or vocabulary
   raises, the run does not crash: the answer is accepted unchecked and
   the trace and event say so.
4. **Graders**: the harness has `grounding_rate` and `coverage_rate`
   graders built on the same checks.

**Limits.** Grounding catches claims that appear nowhere in the tool
results, nothing more. It cannot detect a tool returning wrong data, a
real name attached to the wrong item, or (for English line names) the
wrong operator. A unit-less result carries no unit, so a known
"2040" supports "2040 JPY" and "2040 minutes" alike. Approximations
coarser than the written digits ("about 2000 yen" for 2040) are
reported as ungrounded. For coverage, the caller is responsible for the
required points being right.

## MCP client (`mcp_client.py`)

`initialize -> notifications/initialized -> tools/list -> tools/call`
over newline-delimited JSON-RPC 2.0 on stdio, without an MCP SDK.

**A server is untrusted input**, so `register_mcp_tools` defaults are
defensive:

- tools are namespaced as `<serverInfo.name>__<tool>` (`prefix=""` opts
  out);
- a name that collides with an existing tool raises and registers
  nothing, so a server cannot replace e.g. the jailed, approval-gated
  `write_file`;
- every MCP tool is `approval_required` unless the caller passes
  `approval_required=False` or lists it in `trusted_tools`. Server
  hints such as `readOnlyHint` are not used to relax this;
- each `inputSchema` is checked at registration; a malformed one
  (not an object, `properties` not an object, ...) raises `McpError`
  and registers nothing, instead of crashing later inside a run.
  Argument validation honours `additionalProperties` and boolean
  subschemas. Tool descriptions are passed to the model as they are:
  they are untrusted text.

Protocol: a line with a `method` is the server's own request or
notification, never a response, even when its id equals one of ours.
`ping` is answered; any other server request gets error -32601. The
server must answer the handshake with the protocol version the client
sent (`2024-11-05`), otherwise the client disconnects. Lines longer than
`max_message_chars` (default 4 MiB) are not read into memory; they break
the connection.

Failure behaviour: a server that dies, hangs or never starts surfaces as
`McpError`, which the runtime turns into an error tool message. Reads
go through a daemon reader thread and a queue with **one deadline per
request** (`request_timeout_s`, default 30s) measured from when the
request was sent; notifications and unrelated lines do not extend it.
After EOF, a timeout or a broken pipe the client is *broken* and later
requests fail immediately. Limit: writes to the server's stdin are not
time-bounded, so a server that stops reading while it is sent more than
a pipe buffer's worth of data could still block a call. Calls to one
server are serialized (one stdio pipe). Tests: `tests/test_mcp_safety.py`,
`tests/test_mcp_resilience.py`, `tests/test_mcp_hostile.py` (a fixture
server with malformed schemas, pings, unknown requests, a wrong
protocol version, an oversized line and injected text).

## Tools

**Bundled (`tools.py`, offline and deterministic):**
`calculator` evaluates arithmetic by walking the AST against a whitelist
of operators, functions (`sqrt`, `log`, `sin`, `cos`, `floor`, `ceil`,
`abs`) and constants; it never calls `eval()`, so `__import__('os')` is
rejected structurally, as are exponents above 1000 and a number glued
to a name (`1if`). Integer arithmetic is exact (`123456789*987654321`
is 121932631112635269, and `/` between integers is computed exactly
before it is rounded once), up to 4300 digits; as soon as a float is
involved it is IEEE-754 double precision. Errors are `ValueError`
(rejected input, complex or oversized results, bad function calls) or
`ArithmeticError` (division by zero, float overflow), never a
`TypeError`. `unit_convert` covers length, weight and temperature with
exact factors. `kb_search` does keyword search over 8 short built-in
documents.

**Workspace tools (`workspace_tools.py`):** `list_dir`, `read_file`,
`write_file`, `search_files`, jailed to a root directory. Paths are
resolved (`..`, absolute paths, symlinks) and anything outside the root
is rejected before the filesystem is touched. To close the
check-then-use window, on platforms with `dir_fd` and `O_NOFOLLOW`
(Linux, macOS) the tools re-walk the resolved path from a root
descriptor without following symlinks, so a directory swapped for a
symlink after the check makes the access fail (tested). Reads are
**bounded**: at most a few bytes per allowed character are read from
disk, never the whole file, and a truncated read says how large the
file is. Binary files are refused, writes are capped and
`approval_required` by default. `search_files` falls back to
token-overlap matches when an exact substring search finds nothing.
**This is a path jail, not an OS sandbox**: it constrains these tools,
not the process or the network.

## Eval harness (`harness.py`)

Tasks are data (`eval/tasks.json`): `{id, prompt, tools, graders}`.
Graders: `answer_contains`, `answer_exact`, `answer_regex`,
`answer_numeric` (value within a tolerance: computed quantities are
graded by value, not by a rounded string), `grounding_rate`,
`coverage_rate`, `tool_called` (with argument matchers, including
`$expr_equals`, evaluated by the safe calculator), `max_steps`,
`no_tool_errors`, `no_tool_calls`, `stop_reason`. Each returns pass/fail
and a reason; run records keep the final answer for auditing. A task
with no graders, or an unknown grader type, makes the tasks file
invalid.

The baseline gate (`handwritten-agent-eval`, run from the repo root):

- `--baseline` writes a compact baseline: per task, the pass counts and
  a SHA-256 **fingerprint** of the task definition (prompt, tools, step
  budget, graders, system prompt). It is deliberately not a copy of the
  results file.
- exit **2** when the comparison is not evidence: the tasks file is
  invalid, nothing was graded (e.g. the model server is down), the
  infrastructure failure rate exceeds `--max-infra-rate` (0.2), a task
  the baseline measured has no graded run, **a baseline task was
  deleted, a task's fingerprint changed** (a loosened grader, an edited
  prompt), or the baseline has no fingerprints. Deleting or loosening a
  failing task cannot turn the gate green. `--baseline` refuses to
  snapshot an invalid run.
- exit **1** on a statistically significant regression: a one-sided
  Fisher exact test on passed/graded counts with `p <= --alpha` (0.05),
  per task or pooled over tasks. Smaller drops are reported as noise.
  The test has little power at small run counts: with 3 runs per task
  only 3/3 -> 0/3 is flagged, with 10 runs 10/10 -> 6/10. The report
  states the detectable drop; `eval/results.md` has the numbers. Use
  `--runs 10` or more.
- exit **0** otherwise.

`model_error` runs are infrastructure failures: excluded from pass
rates and counted separately. Reports show per-task pass-rate
distributions, not a best run.

**In CI**, the gate runs offline with `--replay eval/scripted/cassettes`:
one cassette per task, recorded by `eval/record_scripted.py` from
**hand-written (scripted) responses** played through the real runtime,
tools and graders, and labelled `"source": "scripted"`. Replay is
deterministic, so any drop fails, and a runtime change that alters what
the model would be sent fails strict replay. This checks the runtime,
tools and graders; it says nothing about any real model. Tests:
`tests/test_harness.py`, `tests/test_eval_gate.py`,
`tests/test_eval_tasks.py`, `tests/test_scripted_gate.py`.

## Record and replay (`models.py`)

`RecordingModel` wraps a model and writes every request (messages and
tool specs) and response to a JSON cassette, optionally with a `meta`
label such as its source. `ReplayModel` plays it back; in strict mode
(default) any difference between the incoming and the recorded request
raises `ReplayMismatchError`. Tools still run for real during replay. A
recorded Ollama run (`eval/cassettes/`, recorded with
`eval/record_cassette.py`) is replayed in the tests.

## Tests and measurements

- **pytest: 328 tests (327 pass, 1 skipped** unless
  `TRAVEL_MCP_PROJECT_DIR` is set). They use `ScriptedModel`, replay
  cassettes and fixture MCP servers: no network and no LLM. A few use
  short real sleeps to exercise timeouts and concurrency. Seeded fuzz
  tests (stdlib `random` only) check that the calculator, the schema
  validator and the claim extractors never fail outside their
  documented error types over thousands of inputs. ruff and mypy are
  clean.
- **Scripted replay gate (CI): 10/10.** Not a model result: the
  responses are hand-written (see "Eval harness").
- **Live eval (Ollama, qwen2.5:3b-instruct, 10 tasks x 3 runs,
  2026-12-09): 29/30. Stale.** It was produced by an earlier version of
  the harness and graders (convert-2 and chain-2 were graded by
  substring then, grounding was looser) and has not been re-run against
  the current tasks; its files are in `eval/archive/`. It will be
  updated only by re-running the suite (`eval/results.md` has the
  command, with 10 runs per task). Results from a 3B model vary between
  runs and are not claimed as stable performance.

## Deliberately not included

- **Handoffs / agent-to-agent protocols**: delegation is a tool-level
  mechanism; protocol-level interop is outside a minimal runtime.
- **Code-as-action agents** (smolagents' CodeAgent): they need arbitrary
  code execution and a real sandbox, the opposite of the safe calculator.
- **Pydantic-style typed output**: it would require pydantic; validation
  uses the schema subset in `validation.py` instead.

## Out of scope

- Token-level streaming (events are per step).
- Memory across sessions (checkpoints resume a run; they are not
  long-term memory).
- Real cancellation of tool calls (see "Tool timeouts").
- OS-level sandboxing (the workspace jail constrains paths only).
- Real token counts or billing (budgets use the characters/4 estimate).
- Production-grade durability (retries cover transient model errors
  only; checkpoints are not signed).

## License

MIT
