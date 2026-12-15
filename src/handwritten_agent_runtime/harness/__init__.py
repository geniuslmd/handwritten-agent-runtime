"""A formal evaluation harness: tasks as data, composable graders,
a baseline regression gate.

Modules: :mod:`.graders` (the graders), :mod:`.suite` (tasks file,
running a suite, run records), :mod:`.gate` (fingerprints, baseline,
Fisher test, comparison), :mod:`.report` (Markdown report) and
:mod:`.cli` (``handwritten-agent-eval``). Everything public is
re-exported here.

Tasks live in a JSON file (default ``eval/tasks.json``), not in code:

```json
{
  "system_prompt": "optional, applied to every task",
  "tasks": [
    {
      "id": "calc-1",
      "prompt": "What is 123 * 45 + 6? Use the calculator tool.",
      "tools": ["calculator"],
      "max_steps": 6,
      "graders": [
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": {"$expr_equals": 5541}}},
        {"type": "answer_contains", "terms": ["5541"]},
        {"type": "stop_reason", "value": "final_answer"}
      ]
    }
  ]
}
```

Graders (each returns pass/fail plus a human-readable reason):

- ``answer_contains`` — every term appears in the final answer
  (``case_sensitive`` optional, default false)
- ``answer_exact`` — the stripped final answer equals ``value``
- ``answer_regex`` — ``pattern`` matches the final answer
- ``answer_numeric`` — some number extracted from the final answer is
  within ``tolerance`` of ``value`` (use this instead of
  ``answer_contains`` for computed quantities: exact-string matching
  a rounded rendering like "3.11" fails a correct "3.10686")
- ``grounding_rate`` — the fraction of the final answer's verifiable
  claims (unit-anchored numbers, plus names if the vocabulary has
  name kinds; see :mod:`handwritten_agent_runtime.grounding`) that
  are grounded in the run's tool results is at least ``min_rate``;
  optional ``claim_types`` restricts the kinds, optional
  ``vocabulary`` picks ``"generic"`` (default) or ``"rail"``
- ``coverage_rate`` — the recall twin: the fraction of *required
  points* present in the final answer is at least ``min_rate``.
  Required points come from the spec's ``required`` list, or with
  ``required_from_tools: true`` they are derived from the run's tool
  results (every name the vocabulary's name kinds find there, e.g.
  every rail line with ``"vocabulary": "rail"``). The failure reason
  lists what was omitted
- ``tool_called`` — the tool was called; optional ``args`` matchers
  must all match at least one call; ``absent: true`` inverts it
- ``max_steps`` — the run used at most ``value`` steps
- ``no_tool_errors`` — no tool message is an error
- ``no_tool_calls`` — the model called no tools at all
- ``stop_reason`` — the run's stop reason equals ``value``

Argument matchers: a literal matches by equality (numbers with float
tolerance); a dict matches a subset recursively; the operator forms
``{"$expr_equals": n}`` (the actual value is an arithmetic expression,
evaluated with the runtime's safe calculator), ``{"$contains": s}``
and ``{"$regex": p}`` are also available.

Runs that end in ``model_error`` are infrastructure failures, not
model results: they are excluded from pass rates and counted
separately in the report.

The report also carries each task's average *estimated* token usage
(the runtime's characters/4 estimate, summed over the run's model
calls) — an accounting signal, not billing data.

Live runs: ``handwritten-agent-eval`` calls a local Ollama model
(``--model``, default qwen2.5:3b-instruct) 10 times per task by
default (``--runs``), after one warm-up call so a cold model load is
not counted as a failure; an unreachable model exits 2 at once.
``--options JSON`` sends Ollama sampling options with every request
(default: none, so the model's and Ollama's defaults apply). The
results file records every run's answer, grades and tool calls, the
commit the run was measured at, and the serving environment (Ollama
version, model digest and details, the sampling options sent and the
model's default parameters).

Baseline gate: ``handwritten-agent-eval --baseline`` (or ``python -m
handwritten_agent_runtime.harness --baseline``) snapshots the current
run to ``eval/baseline.json``. The baseline is a compact record, not a
copy of the results file: the model label, the grader version (a hash
of the grading code only, see :func:`grader_version`), the git commit
the run was measured at (``measured_at_commit``, with a dirty flag;
informational), and per task the pass counts and a SHA-256
fingerprint of the task definition (prompt, tools, step budget,
graders, system prompt; see
:func:`task_fingerprint`). A normal run compares against the baseline
and exits with:

- ``2`` — the comparison is not evidence of anything: the tasks file
  is invalid (a task with no graders, an unknown grader type, a
  duplicate id), no run was graded at all, the share of
  infrastructure failures exceeds ``--max-infra-rate`` (default 0.2),
  a task the baseline measured has no graded run now, a baseline task
  is missing from the tasks file, a task's definition differs from
  the one the baseline was taken with, the run used another model or
  other grading code than the baseline, or the baseline is in an
  older format. Deleting a failing task, loosening its grader or
  editing a grader therefore cannot turn a red gate green.
  ``--baseline`` refuses to snapshot an invalid run, too.
- ``1`` — a statistically significant regression: a one-sided Fisher
  exact test on passed/graded counts gives ``p <= --alpha`` (default
  0.05) for a task, or for all common tasks pooled. Pass-rate drops
  that are not significant are reported as noise and do not fail the
  gate. The test has little power at small run counts: with 3 runs
  per task a single-task drop is flagged only at 3/3 -> 0/3 (with 10
  runs, at 10/10 -> 6/10); the report states the smallest detectable
  drop for the run count used.
- ``0`` — otherwise.

``--replay DIR`` runs the suite against recorded cassettes
(``DIR/<task id>.json``) instead of a model, once per task by
default. Replayed runs are
deterministic, so every pass-count drop is a regression, and a
runtime change that alters what the model would be sent (messages,
tool specs) fails strict replay as an infrastructure error. CI runs
this against the scripted cassettes in ``eval/scripted/``.

Without a baseline the run still works and the report says so.
"""

from .cli import main
from .gate import (
    BASELINE_FORMAT,
    compare_suites,
    fisher_drop_p_value,
    gate_problems,
    grader_version,
    load_baseline,
    make_baseline,
    min_detectable_drop,
    save_baseline,
    task_fingerprint,
)
from .graders import GradeResult, arg_matches, grade_run
from .report import render_report
from .suite import (
    RunRecord,
    SuiteResult,
    TaskResult,
    load_tasks,
    run_suite,
    validate_tasks,
)

__all__ = [
    "BASELINE_FORMAT",
    "GradeResult",
    "RunRecord",
    "SuiteResult",
    "TaskResult",
    "arg_matches",
    "compare_suites",
    "fisher_drop_p_value",
    "gate_problems",
    "grade_run",
    "grader_version",
    "load_baseline",
    "load_tasks",
    "main",
    "make_baseline",
    "min_detectable_drop",
    "render_report",
    "run_suite",
    "save_baseline",
    "task_fingerprint",
    "validate_tasks",
]
