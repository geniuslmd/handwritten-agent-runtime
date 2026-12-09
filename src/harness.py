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
  claims (rail-line names, unit-anchored numbers; see
  :mod:`src.grounding`) that appear in the run's tool results is at
  least ``min_rate``; optional ``claim_types`` restricts the kinds
- ``coverage_rate`` — the recall twin: the fraction of *required
  points* present in the final answer is at least ``min_rate``.
  Required points come from the spec's ``required`` list, or with
  ``required_from_tools: true`` they are derived from the run's tool
  results (every rail-line name the tools returned). The failure
  reason lists what was omitted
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

Baseline gate: ``python -m src.harness --baseline`` snapshots the
current results to ``eval/baseline.json``. A normal run compares
against the baseline, lists regressions (pass rate dropped) and
improvements, and exits non-zero when regressions exist — so the
suite can gate CI. Without a baseline the run still works and the
report says so.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .grounding import (
    GroundingConfig,
    check_coverage,
    check_grounding,
    required_line_names,
    tool_corpus,
)
from .models import OllamaModel
from .runtime import Agent, RunResult, ToolRegistry
from .tools import build_registry, calculator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


def _grade_grounding_rate(spec: dict, result: RunResult) -> GradeResult:
    min_rate = float(spec.get("min_rate", 1.0))
    config = GroundingConfig()
    claim_types = spec.get("claim_types")
    if claim_types is not None:
        config = GroundingConfig(
            line_names="line" in claim_types,
            fares="fare_jpy" in claim_types,
            minutes="minutes" in claim_types,
            distances="distance" in claim_types,
        )
    report = check_grounding(result.answer, tool_corpus(result.messages), config)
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
        required = required_line_names(tool_corpus(result.messages))
    else:
        required = [str(p) for p in spec.get("required", [])]
    report = check_coverage(result.answer, required)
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
        }


@dataclass
class TaskResult:
    task_id: str
    runs: list[RunRecord] = field(default_factory=list)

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_label,
            "created_at": self.created_at,
            "runs_per_task": self.runs_per_task,
            "tasks": {
                t.task_id: {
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
        task_result = TaskResult(task_id=str(task.get("id", "?")))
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
                )
            )
        suite.tasks.append(task_result)
    return suite


# ---------------------------------------------------------------------------
# Baseline + comparison
# ---------------------------------------------------------------------------


def save_baseline(suite: SuiteResult, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(suite.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_suites(
    baseline: dict[str, Any], current: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Compare per-task pass rates; regressions are drops."""
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    new_tasks: list[dict[str, Any]] = []
    removed_tasks: list[dict[str, Any]] = []
    base_tasks = baseline.get("tasks", {})
    cur_tasks = current.get("tasks", {})
    for task_id, cur in cur_tasks.items():
        if task_id not in base_tasks:
            new_tasks.append({"task": task_id, "current": cur.get("pass_rate")})
            continue
        base_rate = base_tasks[task_id].get("pass_rate")
        cur_rate = cur.get("pass_rate")
        if base_rate is None or cur_rate is None:
            continue
        entry = {"task": task_id, "baseline": base_rate, "current": cur_rate}
        if cur_rate < base_rate:
            regressions.append(entry)
        elif cur_rate > base_rate:
            improvements.append(entry)
    for task_id in base_tasks:
        if task_id not in cur_tasks:
            removed_tasks.append(
                {"task": task_id, "baseline": base_tasks[task_id].get("pass_rate")}
            )
    return {
        "regressions": regressions,
        "improvements": improvements,
        "new_tasks": new_tasks,
        "removed_tasks": removed_tasks,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _rate_text(rate: Optional[float]) -> str:
    return "—" if rate is None else f"{rate:.0%}"


def render_report(
    suite: SuiteResult,
    comparison: Optional[dict[str, list[dict[str, Any]]]] = None,
    baseline_note: Optional[str] = None,
) -> str:
    lines = [
        "# Eval report",
        "",
        f"- model: {suite.model_label}",
        f"- created: {suite.created_at}",
        f"- runs per task: {suite.runs_per_task}",
        "",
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
        if comparison["regressions"]:
            lines.append("**Regressions** (pass rate dropped):")
            for entry in comparison["regressions"]:
                lines.append(
                    f"- {entry['task']}: "
                    f"{_rate_text(entry['baseline'])} -> "
                    f"{_rate_text(entry['current'])}"
                )
            lines.append("")
        if comparison["improvements"]:
            lines.append("Improvements:")
            for entry in comparison["improvements"]:
                lines.append(
                    f"- {entry['task']}: "
                    f"{_rate_text(entry['baseline'])} -> "
                    f"{_rate_text(entry['current'])}"
                )
            lines.append("")
        if not comparison["regressions"] and not comparison["improvements"]:
            lines.append("No pass-rate changes versus the baseline.")
            lines.append("")
        for entry in comparison["new_tasks"]:
            lines.append(f"- new task (no baseline): {entry['task']}")
        for entry in comparison["removed_tasks"]:
            lines.append(f"- removed task: {entry['task']}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tasks file + CLI
# ---------------------------------------------------------------------------


def load_tasks(path: str | Path) -> tuple[list[dict], Optional[str]]:
    """Load a tasks file; returns (tasks, shared system prompt)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    return list(data.get("tasks", [])), data.get("system_prompt")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="src.harness",
        description="Run the eval suite (tasks as data) with a baseline gate.",
    )
    parser.add_argument("--tasks", default=str(PROJECT_ROOT / "eval/tasks.json"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model", default="qwen2.5:3b-instruct",
                        help="Ollama model name")
    parser.add_argument("--report", default=str(PROJECT_ROOT / "eval/report.md"))
    parser.add_argument(
        "--results", default=str(PROJECT_ROOT / "eval/harness_results.json")
    )
    parser.add_argument(
        "--baseline-file", default=str(PROJECT_ROOT / "eval/baseline.json")
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="snapshot this run as the new baseline and exit 0",
    )
    args = parser.parse_args(argv)

    tasks, system_prompt = load_tasks(args.tasks)
    suite = run_suite(
        tasks,
        model_factory=lambda task: OllamaModel(model=args.model),
        runs=args.runs,
        model_label=f"ollama/{args.model}",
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

    baseline_path = Path(args.baseline_file)
    if args.baseline:
        save_baseline(suite, baseline_path)
        report = render_report(
            suite,
            comparison=None,
            baseline_note=(
                f"Baseline created from this run and saved to "
                f"{baseline_path.name}; no comparison performed."
            ),
        )
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"baseline saved to {baseline_path}")
        return 0

    if baseline_path.exists():
        comparison = compare_suites(load_baseline(baseline_path), current)
        report = render_report(suite, comparison=comparison)
        Path(args.report).write_text(report, encoding="utf-8")
        if comparison["regressions"]:
            print(
                "REGRESSIONS: "
                + ", ".join(e["task"] for e in comparison["regressions"])
            )
            return 1
        print("no regressions versus baseline")
        return 0

    report = render_report(
        suite,
        comparison=None,
        baseline_note=(
            "No baseline found; comparison skipped. Run with --baseline "
            "to snapshot one."
        ),
    )
    Path(args.report).write_text(report, encoding="utf-8")
    print("no baseline found; comparison skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
