"""Running a suite: load and validate tasks, run each task N times,
and aggregate the records.
"""


from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..runtime import Agent, ToolRegistry
from ..tools import build_registry
from .gate import grader_version, task_fingerprint
from .graders import _GRADERS, GradeResult, grade_run
from .provenance import git_state


@dataclass
class RunRecord:
    task_id: str
    run_no: int
    passed: bool | None  # None when the run is an infra failure
    infra_error: bool
    stop_reason: str
    steps: int
    grades: list[GradeResult] = field(default_factory=list)
    note: str = ""
    # Mean grounding rate of this run when a grounding_rate grader was
    # present; None otherwise.
    grounding_rate: float | None = None
    # Estimated total tokens of the run (runtime usage accounting).
    tokens_est: int = 0
    # The final answer (truncated), so failures can be audited later.
    answer: str | None = None
    # Every tool call the model made, in order: step, tool name and
    # arguments as requested.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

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
            "tool_calls": self.tool_calls,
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
    def pass_rate(self) -> float | None:
        if self.graded_runs == 0:
            return None
        return self.passed_runs / self.graded_runs

    @property
    def grounding_rate(self) -> float | None:
        """Mean per-run grounding rate; None when unmeasured."""
        rates = [
            r.grounding_rate for r in self.runs if r.grounding_rate is not None
        ]
        if not rates:
            return None
        return sum(rates) / len(rates)

    @property
    def avg_tokens_est(self) -> float | None:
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
    # The git commit the run was measured at and whether the checkout
    # had uncommitted changes (see provenance.git_state); None when the
    # code did not run from a git checkout.
    measured_at_commit: str | None = None
    measured_tree_dirty: bool | None = None
    # What served the model calls (live runs: Ollama version, model
    # digest and details, sampling options; see OllamaModel.describe).
    environment: dict[str, Any] = field(default_factory=dict)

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
            "grader_version": grader_version(),
            "created_at": self.created_at,
            "measured_at_commit": self.measured_at_commit,
            "measured_tree_dirty": self.measured_tree_dirty,
            "environment": self.environment,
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


def _tool_calls(result: Any) -> list[dict[str, Any]]:
    """The tool calls of a run, from its assistant messages."""
    calls: list[dict[str, Any]] = []
    step = 0
    for message in result.messages:
        if message.role != "assistant":
            continue
        step += 1
        for call in message.tool_calls:
            calls.append(
                {"step": step, "name": call.name, "arguments": call.arguments}
            )
    return calls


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
    system_prompt: str | None = None,
    agent_kwargs: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> SuiteResult:
    """Run every task ``runs`` times and grade every run.

    ``model_factory(task)`` must return a fresh model per run;
    ``environment`` describes what serves it and is stored as given. A run
    whose stop reason is ``model_error`` — or that raises — is recorded
    as an infrastructure failure and excluded from the pass rate.
    The git commit of the code that runs is recorded before the first
    task (:func:`.provenance.git_state`).
    """
    commit, dirty = git_state()
    suite = SuiteResult(
        model_label=model_label,
        runs_per_task=runs,
        tasks=[],
        created_at=datetime.now(UTC).isoformat(),
        measured_at_commit=commit,
        measured_tree_dirty=dirty,
        environment=dict(environment or {}),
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
                    tool_calls=_tool_calls(result),
                )
            )
        suite.tasks.append(task_result)
    return suite




def validate_tasks(tasks: list[Any]) -> list[str]:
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


def load_tasks(path: str | Path) -> tuple[list[dict], str | None]:
    """Load a tasks file; returns (tasks, shared system prompt)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    return list(data.get("tasks", [])), data.get("system_prompt")
