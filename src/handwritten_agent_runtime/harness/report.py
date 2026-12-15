"""The Markdown report of a suite run.
"""


from __future__ import annotations

import json
from typing import Any

from .gate import min_detectable_drop
from .suite import SuiteResult


def _rate_text(rate: float | None) -> str:
    return "—" if rate is None else f"{rate:.0%}"


def _commit_text(suite: SuiteResult) -> str:
    if suite.measured_at_commit is None:
        return "unknown (not run from a git checkout)"
    dirty = {True: " (with uncommitted changes)", False: "", None: " (dirty state unknown)"}
    return suite.measured_at_commit[:12] + dirty[suite.measured_tree_dirty]


def render_report(
    suite: SuiteResult,
    comparison: dict[str, list[dict[str, Any]]] | None = None,
    baseline_note: str | None = None,
    alpha: float = 0.05,
    gate_notes: list[str] | None = None,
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
        f"- measured at commit: {_commit_text(suite)}",
    ]
    env = suite.environment
    if env:
        lines += [
            f"- Ollama version: {env.get('ollama_version') or 'unknown'}; "
            f"model digest: {env.get('model_digest') or 'unknown'}",
            "- sampling options: "
            + (
                json.dumps(env.get("sampling_options"), sort_keys=True)
                if env.get("sampling_options")
                else "none sent (model parameters "
                + json.dumps(env.get("model_parameters"), sort_keys=True)
                + ", then Ollama's defaults)"
            ),
        ]
    lines.append("")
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
