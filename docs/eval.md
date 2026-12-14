# Eval harness and regression gate

Code: `src/handwritten_agent_runtime/harness/` (`graders.py`,
`suite.py`, `gate.py`, `report.py`, `cli.py`). Results and their
history: `eval/results.md`.

## Tasks and graders

Tasks are data (`eval/tasks.json`): `{id, prompt, tools, graders}`.
Graders: `answer_contains`, `answer_exact`, `answer_regex`,
`answer_numeric` (value within a tolerance: computed quantities are
graded by value, not by a rounded string), `grounding_rate`,
`coverage_rate`, `tool_called` (with argument matchers, including
`$expr_equals`, evaluated by the safe calculator), `max_steps`,
`no_tool_errors`, `no_tool_calls`, `stop_reason`. Each returns pass/fail
and a reason. A task with no graders, or an unknown grader type, makes
the tasks file invalid.

`model_error` runs are infrastructure failures: excluded from pass
rates and counted separately. Reports show per-task pass-rate
distributions, not a best run, and the results file keeps every run's
answer.

## Running it live

`handwritten-agent-eval --baseline` (from the repo root, with
`ollama serve` running) warms the model up with one call, runs every
task 10 times (the live default), and writes the results, the report
and the baseline. An unreachable model exits 2 before any task runs.
Plain `handwritten-agent-eval` then compares against the baseline.

## The baseline

`--baseline` writes a compact record, deliberately not a copy of the
results file:

- the **model label** (`ollama/<model>`, `replay/<source>`);
- the **grader version**: a hash of `harness/graders.py` and every
  package module it imports, directly or transitively, found by
  parsing the sources (`grader_sources()`). That covers the grounding
  engine and vocabularies, the calculator (`tools.py`), `validation.py`
  and the loop (`runtime.py` and its imports); not the CLI, report,
  MCP client or model adapters;
- per task, a SHA-256 **fingerprint** of the task definition (prompt,
  tools, step budget, graders, system prompt) and the pass counts.

## Exit codes

- **2** when the comparison is not evidence: the tasks file is invalid,
  nothing was graded (e.g. the model server is down), the
  infrastructure failure rate exceeds `--max-infra-rate` (0.2), a task
  the baseline measured has no graded run, a baseline task was deleted,
  a task's fingerprint changed (a loosened grader, an edited prompt),
  the run used another model or other grading code than the baseline,
  or the baseline is in an older format. Deleting, loosening or
  re-grading a failing task cannot turn the gate green. `--baseline`
  refuses to snapshot an invalid run.
- **1** on a statistically significant regression: a one-sided Fisher
  exact test on passed/graded counts with `p <= --alpha` (0.05), per
  task or pooled over tasks. Smaller drops are reported as noise. The
  test has little power at small run counts: a 100% task is flagged
  only at 0/3 with 3 runs, 6/10 with 10 runs, 15/20 with 20 runs. The
  report states the detectable drop.
- **0** otherwise.

## The gate in CI: scripted replay

CI cannot call a live model, so it runs
`handwritten-agent-eval --replay eval/scripted/cassettes` (one run per
task by default) against `eval/scripted/baseline.json`. The cassettes
are recorded by `eval/record_scripted.py` from **hand-written
(scripted) responses** (`eval/scripted/scripts.json`) played through
the real runtime, tools and graders, and are labelled
`"source": "scripted"`. Replay is deterministic, so any drop fails, and
a runtime change that alters what the model would be sent fails strict
replay. Because the grader version covers the loop as well, most
changes under `src/` change it; re-create the scripted baseline with
`python eval/record_scripted.py` in the same commit (the gate exits 2
and says so otherwise). This checks the runtime,
tools and graders; it says nothing about any real model.

## Record and replay (`models.py`)

`RecordingModel` wraps a model and writes every request (messages and
tool specs) and response to a JSON cassette, optionally with a `meta`
label such as its source. `ReplayModel` plays it back; in strict mode
(default) any difference between the incoming and the recorded request
raises `ReplayMismatchError`. Tools still run for real during replay. A
recorded Ollama run (`eval/cassettes/`, recorded with
`eval/record_cassette.py`) is replayed in the tests.

Tests: `tests/test_harness.py`, `tests/test_eval_gate.py`,
`tests/test_eval_tasks.py`, `tests/test_scripted_gate.py`,
`tests/test_replay.py`.
