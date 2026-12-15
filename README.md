# handwritten-agent-runtime

[日本語版 README](README.ja.md)

A minimal agent runtime in Python with **no agent framework and no
third-party dependencies**. "Hand-written" means exactly that: the
loop, the tool registry, the MCP client, checkpoints, the eval harness
and the model adapters are implemented in this package directly
against the model APIs (HTTP + JSON) and the MCP wire protocol, with
the standard library only.

It is a learning and portfolio project, not a production framework.
Its claims are meant to be checkable: the details, with the tests that
back each one and the limits next to it, are in [`docs/`](docs/).

## Why write it by hand

Prebuilt agent APIs move fast. LangGraph's
`create_react_agent(messages_modifier=...)`, for example, no longer
works on the current release. Convenient abstractions put the cost of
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

The model only asks for `add(19, 23)`; the runtime validates the
arguments, runs the function and sends the result back.
`tests/test_readme_quickstart.py` runs this block from both READMEs.

## Install and run

```bash
python -m venv .venv && .venv/bin/pip install ".[dev]"

.venv/bin/handwritten-agent                    # scripted demo, prints the trace
.venv/bin/handwritten-agent --ollama "What is 12 * (3 + 4)?"   # a local Ollama model
.venv/bin/python -m pytest -q                  # tests (no network, no LLM)
.venv/bin/ruff check . && .venv/bin/mypy       # lint and type check (as in CI)
.venv/bin/handwritten-agent-eval --baseline    # live eval, 10 runs per task (needs Ollama)
.venv/bin/python examples/file_research.py     # jailed file-research example (scripted)
TRAVEL_MCP_PROJECT_DIR=/path/to/langgraph-mcp-travel-agent \
  .venv/bin/python examples/travel_agent.py    # another project's MCP servers (needs Ollama)
```

`TRAVEL_MCP_PROJECT_DIR` is a checkout of the separate
langgraph-mcp-travel-agent project with its own `.venv`. Python 3.11+;
CI runs ruff, mypy and the tests on 3.11 to 3.13, then the eval gate
against scripted replay cassettes.

## What it does

| Piece | In short | Details |
|---|---|---|
| Loop | ReAct loop; tools from type hints, arguments validated; every tool failure becomes an error message; `stop_reason` on every run; `RunOptions` | [runtime](docs/runtime.md) |
| Tool calls | Parallel by default only for `read_only` tools; honest timeouts (a thread cannot be killed: the model is told, and new writes are refused while an abandoned write still runs) | [runtime](docs/runtime.md) |
| Approval | `approval_required` tools are denied by default; a callback approves, or the run pauses into a checkpoint | [runtime](docs/runtime.md) |
| Checkpoints | Validated, atomic, resumed at most once; written after every tool turn and on model errors, so approved calls never run twice | [runtime](docs/runtime.md) |
| Model errors | Only transient errors are retried, with backoff and `model_retry` events | [runtime](docs/runtime.md) |
| Budgets | Estimated tokens and wall clock; a sub-agent's validated usage counts in the parent | [runtime](docs/runtime.md) |
| Patterns | Plan-and-execute, evaluator-optimizer, sub-agent delegation | [runtime](docs/runtime.md) |
| Grounding | Checks the answer's numbers and names against tool results; coverage catches omissions; pluggable vocabularies | [grounding](docs/grounding.md) |
| MCP | JSON-RPC over stdio without an SDK; servers are untrusted (namespaced, approval-gated, schemas checked) | [mcp](docs/mcp.md) |
| Tools | Calculator without `eval()` and with exact integers; workspace tools jailed to a directory | [tools](docs/tools.md) |
| Eval | Tasks as data, graders, a Fisher-test gate that refuses edited tasks, other models and other grading code | [eval](docs/eval.md) |

## Layout

```
src/handwritten_agent_runtime/
  runtime.py         the loop: Agent, RunOptions, RunResult, retries, budgets
  execution.py       tool execution: threads, timeouts, approval, concurrency
  registry.py        Tool, ToolRegistry: schemas from type hints, validation
  checkpoint.py      checkpoint validation, atomic writes, resume-once claim
  messages.py, context.py, trace.py    messages, context policies, trace
  models.py          ScriptedModel, OllamaModel (urllib), record / replay
  tools.py, workspace_tools.py         bundled and jailed workspace tools
  mcp_client.py      MCP client (JSON-RPC 2.0 over stdio)
  patterns.py        plan-and-execute, evaluator-optimizer, delegation
  validation.py      schema subset for structured output, dynamic enums
  grounding.py, grounding_rail.py      grounding and coverage, vocabularies
  harness/           eval: graders, suite, gate, report, CLI
docs/                the details
eval/                tasks, scripted replay cassettes and baseline, results
```

## Status

- **Tests: 364 (363 pass, 1 skipped** unless `TRAVEL_MCP_PROJECT_DIR`
  is set). No network, no LLM; seeded fuzz tests included. ruff and
  mypy are clean.
- **Scripted replay gate (CI): 10/10.** Not a model result: the
  responses are hand-written.
- **Live eval (qwen2.5:3b-instruct via Ollama, 10 tasks x 10 runs,
  2026-12-14): 97/100**, measured at commit ddf7ab2 with the current
  graders; per-task results and failure reasons in `eval/report.md`,
  history in `eval/results.md`. A 3B model's results vary between
  runs.

## Not included

- Agent-to-agent handoff protocols (delegation is a tool).
- Code-as-action agents: they need a real sandbox.
- Token-level streaming, long-term memory, real token counts or
  billing, OS-level sandboxing, cancelling a running tool call, signed
  checkpoints.

## License

MIT
