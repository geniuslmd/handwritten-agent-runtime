"""The ``handwritten-agent-eval`` command line.
"""


from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..messages import Message
from ..models import OllamaModel, ReplayModel
from .gate import (
    baseline_problems,
    compare_suites,
    gate_problems,
    load_baseline,
    save_baseline,
)
from .report import _rate_text, render_report
from .suite import load_tasks, run_suite, validate_tasks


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


def _warm_up(model_factory: Callable[[dict], Any]) -> str | None:
    """Call the live model once before the suite, so a cold start (the
    model loading into memory) is not counted as an infrastructure
    failure of the first task. Returns an error text if it fails."""
    try:
        model_factory({"id": "warm-up"}).complete(
            [Message(role="user", content="Reply with: ready")], []
        )
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _describe(model_factory: Callable[[dict], Any]) -> dict[str, Any]:
    """The live model's ``describe()`` record (version, digest, sampling
    options), or an empty dict when it has none."""
    model = model_factory({"id": "describe"})
    describe = getattr(model, "describe", None)
    if not callable(describe):
        return {}
    try:
        info = describe()
    except Exception as exc:
        return {"errors": [f"describe: {type(exc).__name__}: {exc}"]}
    return info if isinstance(info, dict) else {}


def main(
    argv: list[str] | None = None,
    model_factory: Callable[[dict], Any] | None = None,
) -> int:
    """CLI entry point. ``model_factory`` overrides the Ollama model
    (used by tests); exit codes are described in the module docstring."""
    parser = argparse.ArgumentParser(
        prog="handwritten-agent-eval",
        description="Run the eval suite (tasks as data) with a baseline gate.",
    )
    parser.add_argument("--tasks", default="eval/tasks.json")
    parser.add_argument(
        "--runs", type=int, default=None,
        help="runs per task (default: 10 for a live model, 1 with --replay)",
    )
    parser.add_argument("--model", default="qwen2.5:3b-instruct",
                        help="Ollama model name")
    parser.add_argument(
        "--options", metavar="JSON", default=None,
        help="Ollama sampling options sent with every request, as a JSON "
        "object (e.g. '{\"temperature\": 0, \"seed\": 1}'); default: none "
        "sent, so the model's and Ollama's defaults apply (recorded in the "
        "results either way)",
    )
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

    options: dict[str, Any] | None = None
    if args.options is not None:
        try:
            options = json.loads(args.options)
        except json.JSONDecodeError as exc:
            print(f"--options is not valid JSON: {exc}")
            return 2
        if not isinstance(options, dict):
            print("--options must be a JSON object")
            return 2

    tasks, system_prompt = load_tasks(args.tasks)
    task_problems = validate_tasks(tasks)
    if task_problems:
        print("INVALID TASKS FILE: " + "; ".join(task_problems))
        return 2
    deterministic = False
    environment: dict[str, Any] = {}
    if args.replay:
        replay_dir = Path(args.replay)
        model_factory = _replay_factory(replay_dir)
        model_label = f"replay/{_cassette_source(replay_dir)}"
        deterministic = True
    elif model_factory is None:
        def model_factory(task: dict) -> Any:
            return OllamaModel(model=args.model, options=options)

        model_label = f"ollama/{args.model}"
        warmup_error = _warm_up(model_factory)
        if warmup_error:
            print(f"MODEL UNREACHABLE: {warmup_error}")
            return 2
        environment = _describe(model_factory)
    else:
        model_label = "custom"
    runs = args.runs if args.runs is not None else (1 if deterministic else 10)
    if runs < 1:
        print("--runs must be >= 1")
        return 2
    suite = run_suite(
        tasks,
        model_factory=model_factory,
        runs=runs,
        model_label=model_label,
        system_prompt=system_prompt,
        environment=environment,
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
    problems.extend(baseline_problems(baseline, suite))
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
