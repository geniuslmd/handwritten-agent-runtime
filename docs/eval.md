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

No sampling options are sent unless `--options '{"temperature": 0,
"seed": 1}'` (any Ollama options, as a JSON object) is given; then
the model's own parameters and Ollama's built-in defaults apply. Either
way the results record what was in effect.

The results file (`eval/harness_results.json` by default) holds, at
the top, the model label, the grader version, `created_at`,
`measured_at_commit` and `measured_tree_dirty`, and for live runs an
`environment` block from `OllamaModel.describe()`: the Ollama version
(`/api/version`), the model digest (`/api/tags`), its details and
default parameters (`/api/show`), and the sampling options sent.
Per task it holds the fingerprint and aggregates; per run the pass
flag, stop reason, steps, every grade with its reason, the grounding
rate, the estimated token total (`tokens_est`, a characters/4
estimate, not billed tokens), the answer (first 2000 characters) and
every tool call (step, tool name, arguments). Model latency and
per-call token counts are not stored.

## The baseline

`--baseline` writes a compact record, deliberately not a copy of the
results file:

- the **model label** (`ollama/<model>`, `replay/<source>`);
- the **grader version**: a hash of the code that decides pass/fail,
  a fixed list in `harness/gate.py` (`GRADER_SOURCES`):
  `harness/graders.py`, the grounding engine and vocabularies
  (`grounding.py`, `grounding_rail.py`), the calculator behind
  `$expr_equals` (`tools.py`) and `validation.py`. Not the loop,
  checkpoints, CLI, report or model adapters: a fix there cannot change
  a grade, so it does not mark a measured baseline stale. A test fails
  if the grading code starts importing a package module that is
  neither hashed nor listed as type-only (`GRADER_IMPORTS_NOT_HASHED`),
  and `tests/test_baseline_freshness.py` fails when a committed
  baseline's grader version is not the current one, so a grader edit
  visibly requires a re-measurement;
- the **commit it was measured at** (`measured_at_commit`, from
  `git rev-parse HEAD` at run time, and `measured_tree_dirty`, true if
  `git status --porcelain` listed anything; both null outside a git
  checkout). This ties the numbers to the code that produced them,
  runtime included. The gate does not compare it;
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
replay. A change to the grading code changes the grader version;
re-create the scripted baseline with `python eval/record_scripted.py`
in the same commit (the gate exits 2 and says so otherwise). This
checks the runtime, tools and graders; it says nothing about any real
model.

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
`tests/test_baseline_freshness.py`, `tests/test_replay.py`.
