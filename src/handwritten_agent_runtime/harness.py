"""A formal evaluation harness: tasks as data, composable graders,
a baseline regression gate.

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

Baseline gate: ``handwritten-agent-eval --baseline`` (or ``python -m
handwritten_agent_runtime.harness --baseline``) snapshots the current
run to ``eval/baseline.json``. The baseline is a compact record, not a
copy of the results file: per task, the pass counts and a SHA-256
fingerprint of the task definition (prompt, tools, step budget,
graders, system prompt; see :func:`task_fingerprint`). The per-run
details stay in the results file. A normal run compares against the
baseline and exits with:

- ``2`` — the comparison is not evidence of anything: the tasks file
  is invalid (a task with no graders, an unknown grader type, a
  duplicate id), no run was graded at all, the share of
  infrastructure failures exceeds ``--max-infra-rate`` (default 0.2),
  a task the baseline measured has no graded run now, a baseline task
  is missing from the tasks file, a task's definition differs from
  the one the baseline was taken with, or the baseline has no
  fingerprints. Deleting a failing task or loosening its grader
  therefore cannot turn a red gate green. ``--baseline`` refuses to
  snapshot an invalid run, too.
- ``1`` — a statistically significant regression: a one-sided Fisher
  exact test on passed/graded counts gives ``p <= --alpha`` (default
  0.05) for a task, or for all common tasks pooled. Pass-rate drops
  that are not significant are reported as noise and do not fail the
  gate. The test has little power at small run counts: with 3 runs
  per task a single-task drop is flagged only at 3/3 -> 0/3, and the
  pooled test needs a drop of several tasks; the report states the
  smallest detectable drop for the run count used. Raise ``--runs``
  for a more sensitive gate.
- ``0`` — otherwise.

``--replay DIR`` runs the suite against recorded cassettes
(``DIR/<task id>.json``) instead of a model. Replayed runs are
deterministic, so every pass-count drop is a regression, and a
runtime change that alters what the model would be sent (messages,
tool specs) fails strict replay as an infrastructure error. CI runs
this against the scripted cassettes in ``eval/scripted/``.

Without a baseline the run still works and the report says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .grounding import (
    GENERIC,
    GroundingConfig,
    Vocabulary,
    check_coverage,
    check_grounding,
    required_names,
    tool_corpus,
    tool_evidence,
    user_texts,
)
from .grounding_rail import RAIL
from .models import OllamaModel, ReplayModel
from .runtime import Agent, RunResult, ToolRegistry
from .tools import build_registry, calculator

# ---------------------------------------------------------------------------
# Grades
# ---------------------------------------------------------------------------


@dataclass
class GradeResult:
    grader: str
    passed: bool
    reason: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grader": self.grader,
            "passed": self.passed,
            "reason": self.reason,
            "data": self.data,
        }


def _tool_calls_of(result: RunResult) -> list:
    return [
        call
        for m in result.messages
        if m.role == "assistant"
        for call in m.tool_calls
    ]


def _numbers_close(a: Any, b: Any) -> Optional[bool]:
    """Float-tolerant comparison when both sides are numeric."""
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return None


def arg_matches(actual: Any, expected: Any) -> bool:
    """Match one argument value against a matcher (see module docstring)."""
    if isinstance(expected, dict) and len(expected) == 1:
        key = next(iter(expected))
        if key == "$expr_equals":
            if not isinstance(actual, str):
                return False
            try:
                value = float(calculator(actual))
            except Exception:
                return False
            return abs(value - float(expected[key])) < 1e-9
        if key == "$contains":
            return str(expected[key]) in str(actual)
        if key == "$regex":
            return re.search(str(expected[key]), str(actual)) is not None
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and arg_matches(actual[key], sub)
            for key, sub in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(arg_matches(a, e) for a, e in zip(actual, expected))
    close = _numbers_close(actual, expected)
    if close is not None:
        return close
    return actual == expected


def _grade_answer_contains(spec: dict, result: RunResult) -> GradeResult:
    terms = [str(t) for t in spec.get("terms", [])]
    answer = result.answer or ""
    haystack = answer if spec.get("case_sensitive") else answer.lower()
    missing = [
        t for t in terms
        if (t if spec.get("case_sensitive") else t.lower()) not in haystack
    ]
    if missing:
        return GradeResult(
            "answer_contains", False,
            f"answer is missing term(s): {missing}",
        )
    return GradeResult("answer_contains", True, f"answer contains {terms}")


def _grade_answer_exact(spec: dict, result: RunResult) -> GradeResult:
    expected = str(spec.get("value", ""))
    actual = (result.answer or "").strip()
    if actual == expected.strip():
        return GradeResult("answer_exact", True, "answer matches exactly")
    return GradeResult(
        "answer_exact", False,
        f"answer {actual[:80]!r} != expected {expected.strip()[:80]!r}",
    )


def _grade_answer_regex(spec: dict, result: RunResult) -> GradeResult:
    pattern = str(spec.get("pattern", ""))
    if re.search(pattern, result.answer or ""):
        return GradeResult("answer_regex", True, f"answer matches /{pattern}/")
    return GradeResult(
        "answer_regex", False, f"answer does not match /{pattern}/"
    )


_ANSWER_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _extract_answer_numbers(text: Optional[str]) -> list[float]:
    return [
        float(m.group(0).replace(",", ""))
        for m in _ANSWER_NUMBER_RE.finditer(text or "")
    ]


def _grade_answer_numeric(spec: dict, result: RunResult) -> GradeResult:
    expected = float(spec.get("value", 0))
    tolerance = float(spec.get("tolerance", 0.0))
    numbers = _extract_answer_numbers(result.answer)
    if not numbers:
        return GradeResult(
            "answer_numeric", False,
            f"answer contains no numbers (expected {expected} ± {tolerance})",
        )
    closest = min(numbers, key=lambda n: abs(n - expected))
    if abs(closest - expected) <= tolerance:
        return GradeResult(
            "answer_numeric", True,
            f"answer contains {closest}, within {tolerance} of {expected}",
        )
    return GradeResult(
        "answer_numeric", False,
        f"closest number in answer is {closest}, not within {tolerance} "
        f"of {expected} (numbers found: {numbers})",
    )


_VOCABULARIES: dict[str, Vocabulary] = {"generic": GENERIC, "rail": RAIL}


def _vocabulary(spec: dict) -> Vocabulary:
    name = spec.get("vocabulary", "generic")
    if name not in _VOCABULARIES:
        raise ValueError(
            f"unknown vocabulary {name!r}; known: {sorted(_VOCABULARIES)}"
        )
    return _VOCABULARIES[name]


def _grade_grounding_rate(spec: dict, result: RunResult) -> GradeResult:
    min_rate = float(spec.get("min_rate", 1.0))
    claim_types = spec.get("claim_types")
    config = GroundingConfig(
        vocabulary=_vocabulary(spec),
        kinds=None if claim_types is None else frozenset(claim_types),
    )
    report = check_grounding(
        result.answer,
        tool_evidence(result.messages),
        config,
        given=user_texts(result.messages),
    )
    data = {"rate": report.rate, "total": report.total,
            "grounded": len(report.grounded),
            "unverified": len(report.unverified)}
    if report.rate >= min_rate:
        return GradeResult(
            "grounding_rate", True,
            f"grounding rate {report.rate:.2f} "
            f"({len(report.grounded)}/{report.total} claims) "
            f">= min_rate {min_rate}",
            data=data,
        )
    ungrounded = ", ".join(c.text for c in report.ungrounded)
    return GradeResult(
        "grounding_rate", False,
        f"grounding rate {report.rate:.2f} "
        f"({len(report.grounded)}/{report.total} claims) "
        f"< min_rate {min_rate}; ungrounded: {ungrounded}",
        data=data,
    )


def _grade_coverage_rate(spec: dict, result: RunResult) -> GradeResult:
    min_rate = float(spec.get("min_rate", 1.0))
    if spec.get("required_from_tools"):
        vocabulary = _vocabulary(spec)
        if not vocabulary.names:
            raise ValueError(
                "required_from_tools needs a vocabulary with name kinds "
                f"({vocabulary.name!r} has none); set \"vocabulary\""
            )
        required = required_names(tool_corpus(result.messages), vocabulary)
    else:
        required = [str(p) for p in spec.get("required", [])]
    report = check_coverage(result.answer, required, _vocabulary(spec))
    data = {
        "rate": report.rate,
        "required": report.total,
        "present": len(report.present),
        "missing": list(report.missing),
    }
    if report.rate >= min_rate:
        return GradeResult(
            "coverage_rate", True,
            f"coverage rate {report.rate:.2f} "
            f"({len(report.present)}/{report.total} required points) "
            f">= min_rate {min_rate}",
            data=data,
        )
    return GradeResult(
        "coverage_rate", False,
        f"coverage rate {report.rate:.2f} "
        f"({len(report.present)}/{report.total} required points) "
        f"< min_rate {min_rate}; missing: {', '.join(report.missing)}",
        data=data,
    )


def _grade_tool_called(spec: dict, result: RunResult) -> GradeResult:
    name = str(spec.get("tool", ""))
    calls = [c for c in _tool_calls_of(result) if c.name == name]
    if spec.get("absent"):
        if calls:
            return GradeResult(
                "tool_called", False,
                f"tool {name} was called {len(calls)} time(s) but must not be",
            )
        return GradeResult("tool_called", True, f"tool {name} was not called")
    if not calls:
        called = sorted({c.name for c in _tool_calls_of(result)})
        return GradeResult(
            "tool_called", False,
            f"tool {name} was never called (called: {called or 'none'})",
        )
    matchers = spec.get("args")
    if not matchers:
        return GradeResult(
            "tool_called", True, f"tool {name} called {len(calls)} time(s)"
        )
    for call in calls:
        if all(
            key in call.arguments
            and arg_matches(call.arguments[key], matcher)
            for key, matcher in matchers.items()
        ):
            return GradeResult(
                "tool_called", True,
                f"tool {name} called with matching args {call.arguments}",
            )
    seen = [c.arguments for c in calls]
    return GradeResult(
        "tool_called", False,
        f"tool {name} called but no call matched args {matchers}; saw {seen}",
    )


def _grade_max_steps(spec: dict, result: RunResult) -> GradeResult:
    limit = int(spec.get("value", 0))
    if result.steps <= limit:
        return GradeResult(
            "max_steps", True, f"used {result.steps} step(s), limit {limit}"
        )
    return GradeResult(
        "max_steps", False, f"used {result.steps} step(s), limit {limit}"
    )


def _grade_no_tool_errors(spec: dict, result: RunResult) -> GradeResult:
    errors = [
        m.content[:100]
        for m in result.messages
        if m.role == "tool" and m.is_error
    ]
    if errors:
        return GradeResult(
            "no_tool_errors", False, f"tool error(s): {errors}"
        )
    return GradeResult("no_tool_errors", True, "no tool errors")


def _grade_no_tool_calls(spec: dict, result: RunResult) -> GradeResult:
    calls = _tool_calls_of(result)
    if calls:
        names = [c.name for c in calls]
        return GradeResult(
            "no_tool_calls", False, f"tools were called: {names}"
        )
    return GradeResult("no_tool_calls", True, "no tools called")


def _grade_stop_reason(spec: dict, result: RunResult) -> GradeResult:
    expected = str(spec.get("value", ""))
    if result.stop_reason == expected:
        return GradeResult(
            "stop_reason", True, f"stop_reason is {expected}"
        )
    return GradeResult(
        "stop_reason", False,
        f"stop_reason is {result.stop_reason}, expected {expected}",
    )


_GRADERS: dict[str, Callable[[dict, RunResult], GradeResult]] = {
    "answer_contains": _grade_answer_contains,
    "answer_exact": _grade_answer_exact,
    "answer_regex": _grade_answer_regex,
    "answer_numeric": _grade_answer_numeric,
    "grounding_rate": _grade_grounding_rate,
    "coverage_rate": _grade_coverage_rate,
    "tool_called": _grade_tool_called,
    "max_steps": _grade_max_steps,
    "no_tool_errors": _grade_no_tool_errors,
    "no_tool_calls": _grade_no_tool_calls,
    "stop_reason": _grade_stop_reason,
}


def grade_run(task: dict, result: RunResult) -> list[GradeResult]:
    """Apply every grader of ``task`` to one finished run."""
    grades = []
    for spec in task.get("graders", []):
        grader_type = spec.get("type", "")
        func = _GRADERS.get(grader_type)
        if func is None:
            grades.append(
                GradeResult(grader_type or "?", False,
                            f"unknown grader type: {grader_type!r}")
            )
            continue
        grades.append(func(spec, result))
    return grades


# ---------------------------------------------------------------------------
# Running a suite
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    task_id: str
    run_no: int
    passed: Optional[bool]  # None when the run is an infra failure
    infra_error: bool
    stop_reason: str
    steps: int
    grades: list[GradeResult] = field(default_factory=list)
    note: str = ""
    # Mean grounding rate of this run when a grounding_rate grader was
    # present; None otherwise.
    grounding_rate: Optional[float] = None
    # Estimated total tokens of the run (runtime usage accounting).
    tokens_est: int = 0
    # The final answer (truncated), so failures can be audited later.
    answer: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run_no,
            "passed": self.passed,
            "infra_error": self.infra_error,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "grades": [g.to_dict() for g in self.grades],
            "note": self.note,
            "grounding_rate": self.grounding_rate,
            "tokens_est": self.tokens_est,
            "answer": self.answer,
        }


@dataclass
class TaskResult:
    task_id: str
    runs: list[RunRecord] = field(default_factory=list)
    # task_fingerprint() of the definition these runs were graded under
    fingerprint: str = ""

    @property
    def graded_runs(self) -> int:
        return sum(1 for r in self.runs if not r.infra_error)

    @property
    def passed_runs(self) -> int:
        return sum(1 for r in self.runs if r.passed)

    @property
    def infra_runs(self) -> int:
        return sum(1 for r in self.runs if r.infra_error)

    @property
    def pass_rate(self) -> Optional[float]:
        if self.graded_runs == 0:
            return None
        return self.passed_runs / self.graded_runs

    @property
    def grounding_rate(self) -> Optional[float]:
        """Mean per-run grounding rate; None when unmeasured."""
        rates = [
            r.grounding_rate for r in self.runs if r.grounding_rate is not None
        ]
        if not rates:
            return None
        return sum(rates) / len(rates)

    @property
    def avg_tokens_est(self) -> Optional[float]:
        """Mean estimated tokens over graded (non-infra) runs."""
        values = [r.tokens_est for r in self.runs if not r.infra_error]
        if not values:
            return None
        return sum(values) / len(values)

    @property
    def failure_reasons(self) -> list[str]:
        """Aggregated failing-grader reasons, most frequent first."""
        counts: dict[str, int] = {}
        for run in self.runs:
            for grade in run.grades:
                if not grade.passed:
                    key = f"{grade.grader}: {grade.reason}"
                    counts[key] = counts.get(key, 0) + 1
        return [
            f"{reason} (x{count})" if count > 1 else reason
            for reason, count in sorted(
                counts.items(), key=lambda kv: -kv[1]
            )
        ]


@dataclass
class SuiteResult:
    model_label: str
    runs_per_task: int
    tasks: list[TaskResult]
    created_at: str = ""

    @property
    def total_runs(self) -> int:
        return sum(len(t.runs) for t in self.tasks)

    @property
    def graded_runs(self) -> int:
        return sum(t.graded_runs for t in self.tasks)

    @property
    def infra_runs(self) -> int:
        return sum(t.infra_runs for t in self.tasks)

    @property
    def infra_rate(self) -> float:
        return self.infra_runs / self.total_runs if self.total_runs else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_label,
            "created_at": self.created_at,
            "runs_per_task": self.runs_per_task,
            "tasks": {
                t.task_id: {
                    "fingerprint": t.fingerprint,
                    "pass_rate": t.pass_rate,
                    "passed": t.passed_runs,
                    "graded": t.graded_runs,
                    "infra": t.infra_runs,
                    "grounding_rate": t.grounding_rate,
                    "avg_tokens_est": t.avg_tokens_est,
                    "failure_reasons": t.failure_reasons,
                    "runs": [r.to_dict() for r in t.runs],
                }
                for t in self.tasks
            },
        }


def _registry_for(task: dict) -> ToolRegistry:
    full = build_registry()
    names = task.get("tools")
    if names is None:
        return full
    subset = ToolRegistry()
    for name in names:
        tool = full.get(name)
        if tool is None:
            raise ValueError(f"task {task.get('id')}: unknown tool {name!r}")
        subset.register_tool(tool)
    return subset


def run_suite(
    tasks: list[dict],
    model_factory: Callable[[dict], Any],
    runs: int = 1,
    *,
    model_label: str = "",
    system_prompt: Optional[str] = None,
    agent_kwargs: Optional[dict[str, Any]] = None,
) -> SuiteResult:
    """Run every task ``runs`` times and grade every run.

    ``model_factory(task)`` must return a fresh model per run. A run
    whose stop reason is ``model_error`` — or that raises — is recorded
    as an infrastructure failure and excluded from the pass rate.
    """
    suite = SuiteResult(
        model_label=model_label,
        runs_per_task=runs,
        tasks=[],
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    for task in tasks:
        task_result = TaskResult(
            task_id=str(task.get("id", "?")),
            fingerprint=task_fingerprint(task, system_prompt),
        )
        registry = _registry_for(task)
        for run_no in range(1, runs + 1):
            try:
                agent = Agent(
                    model=model_factory(task),
                    registry=registry,
                    max_steps=int(task.get("max_steps", 6)),
                    tool_timeout_s=float(task.get("tool_timeout_s", 30)),
                    **(agent_kwargs or {}),
                )
                result = agent.run(
                    str(task.get("prompt", "")),
                    system_prompt=task.get("system_prompt", system_prompt),
                )
            except Exception as exc:  # infra, not a model result
                task_result.runs.append(
                    RunRecord(
                        task_id=task_result.task_id,
                        run_no=run_no,
                        passed=None,
                        infra_error=True,
                        stop_reason="exception",
                        steps=0,
                        note=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            if result.stop_reason == "model_error":
                task_result.runs.append(
                    RunRecord(
                        task_id=task_result.task_id,
                        run_no=run_no,
                        passed=None,
                        infra_error=True,
                        stop_reason=result.stop_reason,
                        steps=result.steps,
                        note="model_error: treated as infrastructure failure",
                    )
                )
                continue
            grades = grade_run(task, result)
            run_grounding = next(
                (
                    g.data["rate"]
                    for g in grades
                    if g.grader == "grounding_rate" and "rate" in g.data
                ),
                None,
            )
            task_result.runs.append(
                RunRecord(
                    task_id=task_result.task_id,
                    run_no=run_no,
                    passed=all(g.passed for g in grades),
                    infra_error=False,
                    stop_reason=result.stop_reason,
                    steps=result.steps,
                    grades=grades,
                    grounding_rate=run_grounding,
                    tokens_est=(
                        result.usage.total_tokens_est if result.usage else 0
                    ),
                    answer=(result.answer or "")[:2000] or None,
                )
            )
        suite.tasks.append(task_result)
    return suite


# ---------------------------------------------------------------------------
# Baseline + comparison
# ---------------------------------------------------------------------------


BASELINE_FORMAT = "handwritten-agent-eval-baseline/1"


def task_fingerprint(task: dict, system_prompt: Optional[str] = None) -> str:
    """SHA-256 of everything that defines a task: prompt, tools, step
    budget, graders and the system prompt it runs with.

    The baseline stores it per task; a task whose definition changed
    since the baseline (a loosened grader, an edited prompt) cannot be
    compared against it.
    """
    effective = dict(task)
    effective["system_prompt"] = task.get("system_prompt", system_prompt)
    canonical = json.dumps(
        effective, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_baseline(suite: SuiteResult, *, deterministic: bool = False) -> dict[str, Any]:
    """The baseline record of a suite run.

    Deliberately not the results file: it keeps only what the gate
    compares — per-task fingerprint and pass counts — plus where it
    came from. The per-run details stay in the results file.
    """
    return {
        "format": BASELINE_FORMAT,
        "model": suite.model_label,
        "created_at": suite.created_at,
        "runs_per_task": suite.runs_per_task,
        "deterministic": deterministic,
        "tasks": {
            t.task_id: {
                "fingerprint": t.fingerprint,
                "pass_rate": t.pass_rate,
                "passed": t.passed_runs,
                "graded": t.graded_runs,
            }
            for t in suite.tasks
        },
    }


def save_baseline(
    suite: SuiteResult, path: str | Path, *, deterministic: bool = False
) -> None:
    Path(path).write_text(
        json.dumps(make_baseline(suite, deterministic=deterministic),
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fisher_drop_p_value(
    base_passed: int, base_graded: int, cur_passed: int, cur_graded: int
) -> float:
    """One-sided Fisher exact test for "the pass rate dropped".

    Conditioned on the total number of passes, the current passes are
    hypergeometric; the p-value is the probability of seeing this many
    or fewer passes in the current runs if both sets of runs came from
    the same pass rate. Small values mean the drop is unlikely to be
    run-to-run noise.
    """
    total = base_graded + cur_graded
    successes = base_passed + cur_passed
    if cur_graded == 0 or base_graded == 0:
        return 1.0
    denominator = math.comb(total, cur_graded)
    low = max(0, cur_graded - (total - successes))
    p = sum(
        math.comb(successes, k) * math.comb(total - successes, cur_graded - k)
        for k in range(low, cur_passed + 1)
    )
    return p / denominator


def min_detectable_drop(runs: int, alpha: float) -> Optional[int]:
    """Fewest passes (out of ``runs``) that a perfect ``runs/runs``
    baseline must fall to before the drop is significant at ``alpha``;
    None when no drop at this run count can be."""
    for passed in range(runs - 1, -1, -1):
        if fisher_drop_p_value(runs, runs, passed, runs) <= alpha:
            return passed
    return None


def _counts(entry: dict[str, Any]) -> tuple[int, int]:
    return int(entry.get("passed") or 0), int(entry.get("graded") or 0)


def compare_suites(
    baseline: dict[str, Any],
    current: dict[str, Any],
    alpha: float = 0.05,
    deterministic: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Compare per-task pass counts against a baseline.

    A drop is a *regression* only when the one-sided Fisher exact test
    (:func:`fisher_drop_p_value`) gives ``p <= alpha``; smaller drops
    are listed under ``noise``. The same test runs on the pass counts
    pooled over all tasks present in both (``suite_regression``).
    With ``deterministic=True`` (replayed runs, where run-to-run noise
    cannot exist) every drop is a regression.

    Tasks measured in the baseline but with no graded run now are
    listed under ``unmeasured``; tasks whose fingerprint differs from
    the baseline's (or that the baseline has no fingerprint for) under
    ``changed_tasks``; baseline tasks missing now under
    ``removed_tasks``. All three make a comparison meaningless.
    """
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    noise: list[dict[str, Any]] = []
    unmeasured: list[dict[str, Any]] = []
    changed_tasks: list[dict[str, Any]] = []
    new_tasks: list[dict[str, Any]] = []
    removed_tasks: list[dict[str, Any]] = []
    base_tasks = baseline.get("tasks", {})
    cur_tasks = current.get("tasks", {})
    pooled = [0, 0, 0, 0]
    for task_id, cur in cur_tasks.items():
        if task_id not in base_tasks:
            new_tasks.append({"task": task_id, "current": cur.get("pass_rate")})
            continue
        base = base_tasks[task_id]
        if not base.get("fingerprint") or base.get("fingerprint") != cur.get(
            "fingerprint"
        ):
            changed_tasks.append({"task": task_id, "baseline": base.get("pass_rate")})
            continue
        base_rate = base.get("pass_rate")
        cur_rate = cur.get("pass_rate")
        if base_rate is None:
            continue
        if cur_rate is None:
            unmeasured.append({"task": task_id, "baseline": base_rate})
            continue
        bp, bg = _counts(base)
        cp, cg = _counts(cur)
        pooled = [pooled[0] + bp, pooled[1] + bg, pooled[2] + cp, pooled[3] + cg]
        entry = {
            "task": task_id,
            "baseline": base_rate,
            "current": cur_rate,
            "baseline_counts": [bp, bg],
            "current_counts": [cp, cg],
        }
        if cur_rate < base_rate:
            entry["p_value"] = fisher_drop_p_value(bp, bg, cp, cg)
            significant = deterministic or entry["p_value"] <= alpha
            (regressions if significant else noise).append(entry)
        elif cur_rate > base_rate:
            entry["p_value"] = fisher_drop_p_value(cp, cg, bp, bg)
            (improvements if entry["p_value"] <= alpha else noise).append(entry)
    for task_id in base_tasks:
        if task_id not in cur_tasks:
            removed_tasks.append(
                {"task": task_id, "baseline": base_tasks[task_id].get("pass_rate")}
            )
    suite_regression: list[dict[str, Any]] = []
    bp, bg, cp, cg = pooled
    if bg and cg and cp / cg < bp / bg:
        p_value = fisher_drop_p_value(bp, bg, cp, cg)
        if p_value <= alpha:
            suite_regression.append(
                {
                    "task": "(all common tasks pooled)",
                    "baseline": bp / bg,
                    "current": cp / cg,
                    "baseline_counts": [bp, bg],
                    "current_counts": [cp, cg],
                    "p_value": p_value,
                }
            )
    return {
        "regressions": regressions,
        "suite_regression": suite_regression,
        "improvements": improvements,
        "noise": noise,
        "unmeasured": unmeasured,
        "changed_tasks": changed_tasks,
        "new_tasks": new_tasks,
        "removed_tasks": removed_tasks,
    }


def gate_problems(suite: "SuiteResult", max_infra_rate: float) -> list[str]:
    """Reasons this run cannot serve as evidence (empty when it can)."""
    problems: list[str] = []
    if suite.graded_runs == 0:
        problems.append(
            f"no graded runs: all {suite.total_runs} run(s) were "
            "infrastructure failures (is the model server up?)"
        )
    elif suite.infra_rate > max_infra_rate:
        problems.append(
            f"infrastructure failure rate {suite.infra_rate:.0%} "
            f"({suite.infra_runs}/{suite.total_runs}) exceeds "
            f"--max-infra-rate {max_infra_rate:.0%}"
        )
    return problems


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _rate_text(rate: Optional[float]) -> str:
    return "—" if rate is None else f"{rate:.0%}"


def render_report(
    suite: SuiteResult,
    comparison: Optional[dict[str, list[dict[str, Any]]]] = None,
    baseline_note: Optional[str] = None,
    alpha: float = 0.05,
    gate_notes: Optional[list[str]] = None,
    deterministic: bool = False,
) -> str:
    detectable = min_detectable_drop(suite.runs_per_task, alpha)
    lines = [
        "# Eval report",
        "",
        f"- model: {suite.model_label}",
        f"- created: {suite.created_at}",
        f"- runs per task: {suite.runs_per_task}",
        f"- graded runs: {suite.graded_runs}/{suite.total_runs} "
        f"(infrastructure failures: {suite.infra_runs})",
        "",
    ]
    if gate_notes:
        lines += ["**This run is not valid evidence:**", ""]
        lines += [f"- {note}" for note in gate_notes]
        lines.append("")
    lines += [
        "## Results",
        "",
        "| task | pass rate | passed/graded | infra failures | grounding rate | avg tokens (est) |",
        "|------|-----------|---------------|----------------|---------------|---------------|",
    ]
    total_passed = 0
    total_graded = 0
    for task in suite.tasks:
        total_passed += task.passed_runs
        total_graded += task.graded_runs
        avg_tokens = (
            "—"
            if task.avg_tokens_est is None
            else f"{task.avg_tokens_est:.0f}"
        )
        lines.append(
            f"| {task.task_id} | {_rate_text(task.pass_rate)} | "
            f"{task.passed_runs}/{task.graded_runs} | {task.infra_runs} | "
            f"{_rate_text(task.grounding_rate)} | {avg_tokens} |"
        )
    overall = (
        f"{total_passed / total_graded:.0%}" if total_graded else "—"
    )
    lines.append(
        f"| **overall** | **{overall}** | **{total_passed}/{total_graded}** | | | |"
    )
    lines += ["", "## Failure reasons", ""]
    any_failures = False
    for task in suite.tasks:
        if task.failure_reasons:
            any_failures = True
            lines.append(f"### {task.task_id}")
            for reason in task.failure_reasons:
                lines.append(f"- {reason}")
            lines.append("")
    if not any_failures:
        lines += ["(no failing graders)", ""]
    lines += ["## Baseline comparison", ""]
    if comparison is None:
        lines.append(baseline_note or "No baseline found; comparison skipped.")
    else:
        if baseline_note:
            lines.append(baseline_note)
            lines.append("")
        if deterministic:
            lines.append(
                "Replayed runs are deterministic: every pass-count drop "
                "is a regression (no significance test)."
            )
        else:
            lines.append(
            f"Changes are tested with a one-sided Fisher exact test at "
            f"alpha={alpha}. "
            + (
                f"With {suite.runs_per_task} run(s) per task, a task "
                f"that passed {suite.runs_per_task}/{suite.runs_per_task} "
                "in the baseline is flagged only at "
                f"{detectable}/{suite.runs_per_task} or below."
                if detectable is not None
                else f"With {suite.runs_per_task} run(s) per task no "
                "single-task drop can be significant; only the pooled "
                "suite-level test can flag a regression."
            )
            )
        lines.append("")

        def change(entry: dict[str, Any]) -> str:
            text = (
                f"- {entry['task']}: {_rate_text(entry['baseline'])} -> "
                f"{_rate_text(entry.get('current'))}"
            )
            if "current_counts" in entry:
                bp, bg = entry["baseline_counts"]
                cp, cg = entry["current_counts"]
                text += f" ({bp}/{bg} -> {cp}/{cg}, p={entry['p_value']:.3f})"
            return text

        sections = [
            ("**Regressions** (significant pass-rate drop):", "regressions"),
            ("**Suite-level regression** (pooled):", "suite_regression"),
            ("**Unmeasured** (no graded run now; status unknown):", "unmeasured"),
            ("Improvements (significant):", "improvements"),
            ("Changes within noise (not significant):", "noise"),
        ]
        for title, key in sections:
            if comparison.get(key):
                lines.append(title)
                lines.extend(change(e) for e in comparison[key])
                lines.append("")
        if not any(comparison.get(key) for _, key in sections):
            lines.append("No pass-rate changes versus the baseline.")
            lines.append("")
        for entry in comparison["new_tasks"]:
            lines.append(f"- new task (no baseline): {entry['task']}")
        for entry in comparison["removed_tasks"]:
            lines.append(f"- removed task (in the baseline, not run now): {entry['task']}")
        for entry in comparison.get("changed_tasks", []):
            lines.append(
                f"- changed task (definition differs from the baseline; "
                f"not compared): {entry['task']}"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tasks file + CLI
# ---------------------------------------------------------------------------


def validate_tasks(tasks: list[dict]) -> list[str]:
    """Problems that make a tasks file unusable (empty when it is fine).

    Every task needs a unique non-empty string ``id``, a string
    ``prompt`` and a non-empty list of graders of known types: a task
    with no graders would "pass" every run.
    """
    problems: list[str] = []
    if not tasks:
        problems.append("the tasks file has no tasks")
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            problems.append(f"task #{index + 1} is not an object")
            continue
        task_id = task.get("id")
        where = f"task {task_id!r}" if task_id else f"task #{index + 1}"
        if not isinstance(task_id, str) or not task_id:
            problems.append(f"{where}: missing or empty 'id'")
        elif task_id in seen:
            problems.append(f"{where}: duplicate id")
        else:
            seen.add(task_id)
        if not isinstance(task.get("prompt"), str):
            problems.append(f"{where}: missing 'prompt'")
        graders = task.get("graders")
        if not isinstance(graders, list) or not graders:
            problems.append(f"{where}: no graders (it would pass every run)")
            continue
        for spec in graders:
            kind = spec.get("type") if isinstance(spec, dict) else None
            if kind not in _GRADERS:
                problems.append(f"{where}: unknown grader type {kind!r}")
    return problems


def load_tasks(path: str | Path) -> tuple[list[dict], Optional[str]]:
    """Load a tasks file; returns (tasks, shared system prompt)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    return list(data.get("tasks", [])), data.get("system_prompt")


def _replay_factory(directory: Path) -> Callable[[dict], Any]:
    """One fresh strict ReplayModel per run, from ``<dir>/<task id>.json``."""

    def factory(task: dict) -> Any:
        return ReplayModel(directory / f"{task.get('id')}.json")

    return factory


def _cassette_source(directory: Path) -> str:
    """The ``meta.source`` the cassettes in ``directory`` declare."""
    sources = set()
    for path in sorted(directory.glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8")).get("meta") or {}
        sources.add(str(meta.get("source", "unlabelled")))
    return "+".join(sorted(sources)) or "empty"


def main(
    argv: Optional[list[str]] = None,
    model_factory: Optional[Callable[[dict], Any]] = None,
) -> int:
    """CLI entry point. ``model_factory`` overrides the Ollama model
    (used by tests); exit codes are described in the module docstring."""
    parser = argparse.ArgumentParser(
        prog="handwritten-agent-eval",
        description="Run the eval suite (tasks as data) with a baseline gate.",
    )
    parser.add_argument("--tasks", default="eval/tasks.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model", default="qwen2.5:3b-instruct",
                        help="Ollama model name")
    parser.add_argument(
        "--replay", metavar="DIR",
        help="replay recorded cassettes (DIR/<task id>.json) instead of "
        "calling a model; runs are deterministic, so any pass-count drop "
        "is a regression",
    )
    parser.add_argument("--report", default="eval/report.md")
    parser.add_argument(
        "--results", default="eval/harness_results.json"
    )
    parser.add_argument(
        "--baseline-file", default="eval/baseline.json"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="snapshot this run as the new baseline (refused for runs "
        "with no graded runs or too many infrastructure failures)",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="significance level of the regression test (default 0.05)",
    )
    parser.add_argument(
        "--max-infra-rate", type=float, default=0.2,
        help="fail when more than this share of runs are infrastructure "
        "failures (default 0.2)",
    )
    args = parser.parse_args(argv)

    tasks, system_prompt = load_tasks(args.tasks)
    task_problems = validate_tasks(tasks)
    if task_problems:
        print("INVALID TASKS FILE: " + "; ".join(task_problems))
        return 2
    deterministic = False
    if args.replay:
        replay_dir = Path(args.replay)
        model_factory = _replay_factory(replay_dir)
        model_label = f"replay of {_cassette_source(replay_dir)} cassettes ({replay_dir})"
        deterministic = True
    elif model_factory is None:
        model_factory = lambda task: OllamaModel(model=args.model)  # noqa: E731
        model_label = f"ollama/{args.model}"
    else:
        model_label = "custom"
    suite = run_suite(
        tasks,
        model_factory=model_factory,
        runs=args.runs,
        model_label=model_label,
        system_prompt=system_prompt,
    )
    current = suite.to_dict()
    Path(args.results).write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for task in suite.tasks:
        print(
            f"{task.task_id}: pass_rate={_rate_text(task.pass_rate)} "
            f"({task.passed_runs}/{task.graded_runs}, infra={task.infra_runs})"
        )

    problems = gate_problems(suite, args.max_infra_rate)
    baseline_path = Path(args.baseline_file)
    if args.baseline:
        if problems:
            report = render_report(
                suite, baseline_note="Baseline NOT saved.",
                alpha=args.alpha, gate_notes=problems,
            )
            Path(args.report).write_text(report, encoding="utf-8")
            print("INVALID RUN, baseline not saved: " + "; ".join(problems))
            return 2
        save_baseline(suite, baseline_path, deterministic=deterministic)
        report = render_report(
            suite,
            comparison=None,
            baseline_note=(
                f"Baseline created from this run and saved to "
                f"{baseline_path.name}; no comparison performed."
            ),
            alpha=args.alpha,
        )
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"baseline saved to {baseline_path}")
        return 0

    if not baseline_path.exists():
        report = render_report(
            suite,
            comparison=None,
            baseline_note=(
                "No baseline found; comparison skipped. Run with --baseline "
                "to snapshot one."
            ),
            alpha=args.alpha,
            gate_notes=problems,
        )
        Path(args.report).write_text(report, encoding="utf-8")
        if problems:
            print("INVALID RUN: " + "; ".join(problems))
            return 2
        print("no baseline found; comparison skipped")
        return 0

    baseline = load_baseline(baseline_path)
    if baseline.get("format") != BASELINE_FORMAT:
        problems.append(
            f"{baseline_path} is not a {BASELINE_FORMAT} baseline (it has no "
            "task fingerprints); re-create it with --baseline"
        )
    comparison = compare_suites(
        baseline, current, alpha=args.alpha, deterministic=deterministic
    )
    for key, text in (
        ("unmeasured", "tasks measured in the baseline have no graded run now"),
        ("changed_tasks", "task definitions changed since the baseline "
         "(re-create it with --baseline)"),
        ("removed_tasks", "tasks in the baseline are missing from the tasks file"),
    ):
        if comparison[key]:
            problems.append(f"{text}: " + ", ".join(e["task"] for e in comparison[key]))
    report = render_report(
        suite, comparison=comparison, alpha=args.alpha, gate_notes=problems,
        deterministic=deterministic,
    )
    Path(args.report).write_text(report, encoding="utf-8")
    if problems:
        print("INVALID RUN: " + "; ".join(problems))
        return 2
    flagged = comparison["regressions"] + comparison["suite_regression"]
    if flagged:
        print("REGRESSIONS: " + ", ".join(e["task"] for e in flagged))
        return 1
    if comparison["noise"]:
        print(
            "no significant regressions (changes within noise: "
            + ", ".join(e["task"] for e in comparison["noise"])
            + ")"
        )
    else:
        print("no regressions versus baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
