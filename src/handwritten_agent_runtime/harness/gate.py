"""The baseline gate: fingerprints, the baseline record, the
Fisher exact test and the comparison against a baseline.
"""


from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .suite import SuiteResult

BASELINE_FORMAT = "handwritten-agent-eval-baseline/2"

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent

# The code that decides pass/fail, as paths relative to the package.
# A fixed list, not the graders' transitive imports: those reach the
# agent loop (``RunResult`` lives in ``runtime.py``) and through it most
# of the runtime, so a loop or checkpoint fix would mark every measured
# baseline stale although no grade could change. Which code *produced*
# a run is recorded separately, as the git commit it was measured at
# (``measured_at_commit`` in the results and the baseline).
GRADER_SOURCES: tuple[str, ...] = (
    "grounding.py",  # the grounding_rate / coverage_rate engine
    "grounding_rail.py",  # the "rail" vocabulary
    "harness/graders.py",  # the graders and argument matchers
    "tools.py",  # the calculator behind {"$expr_equals": ...}
    "validation.py",  # tool-argument validation
)

# Package modules the grading code imports without hashing them:
# ``runtime.py`` provides the ``RunResult`` and ``ToolRegistry`` types
# only. tests/test_eval_gate.py fails when the grading code starts to
# import a package module that is in neither list.
GRADER_IMPORTS_NOT_HASHED: tuple[str, ...] = ("runtime.py",)


def _module_file(base: Path, dotted: str) -> Path | None:
    """The package file for ``dotted`` relative to directory ``base``."""
    target = base.joinpath(*dotted.split(".")) if dotted else base
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if candidate.is_file() and _PACKAGE_ROOT in candidate.parents:
            return candidate
    return None


def package_imports(path: Path) -> set[Path]:
    """The package modules ``path`` imports directly (relative imports,
    found by parsing the source)."""
    found: set[Path] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        base = path.parent
        for _ in range(node.level - 1):
            base = base.parent
        module = _module_file(base, node.module or "")
        if module is not None:
            found.add(module)
        for alias in node.names:  # "from . import module"
            name = f"{node.module}.{alias.name}" if node.module else alias.name
            sub = _module_file(base, name)
            if sub is not None:
                found.add(sub)
    return found


def grader_sources() -> list[Path]:
    """The files of :data:`GRADER_SOURCES`, sorted by package path."""
    return [_PACKAGE_ROOT / name for name in sorted(GRADER_SOURCES)]


def grader_version() -> str:
    """SHA-256 (first 16 hex digits) over :func:`grader_sources`.

    Any edit to those files, a comment included, changes it, so a
    baseline records exactly which grading code its pass counts come
    from. Edits elsewhere (the loop, checkpoints, the CLI) do not.
    Paths are hashed relative to the package and line endings are
    normalised, so a CRLF checkout or another install location hashes
    the same.
    """
    digest = hashlib.sha256()
    for path in grader_sources():
        digest.update(path.relative_to(_PACKAGE_ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def task_fingerprint(task: dict, system_prompt: str | None = None) -> str:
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
    compares — the model label, the grader version, per-task
    fingerprints and pass counts — plus when it was made and the git
    commit it was measured at (informational: the gate does not compare
    it). The per-run details stay in the results file.
    """
    return {
        "format": BASELINE_FORMAT,
        "model": suite.model_label,
        "grader_version": grader_version(),
        "created_at": suite.created_at,
        "measured_at_commit": suite.measured_at_commit,
        "measured_tree_dirty": suite.measured_tree_dirty,
        "environment": suite.environment,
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


def baseline_problems(baseline: dict[str, Any], suite: SuiteResult) -> list[str]:
    """Reasons a baseline cannot be compared with this run at all:
    another format, another model, or other grading code."""
    if baseline.get("format") != BASELINE_FORMAT:
        return [
            f"the baseline is not a {BASELINE_FORMAT} baseline (it lacks "
            "task fingerprints or the grader version); re-create it with "
            "--baseline"
        ]
    problems = []
    if baseline.get("model") != suite.model_label:
        problems.append(
            f"the baseline was taken with model {baseline.get('model')!r}, "
            f"this run used {suite.model_label!r}"
        )
    if baseline.get("grader_version") != grader_version():
        problems.append(
            "the grading code changed since the baseline (grader version "
            f"{baseline.get('grader_version')} -> {grader_version()}); "
            "re-create the baseline with --baseline"
        )
    return problems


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


def min_detectable_drop(runs: int, alpha: float) -> int | None:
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


def gate_problems(suite: SuiteResult, max_infra_rate: float) -> list[str]:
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
