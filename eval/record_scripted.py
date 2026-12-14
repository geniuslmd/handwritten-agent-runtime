"""Record the scripted cassettes and the CI baseline.

The CI eval gate cannot call a live model, so it replays cassettes.
These cassettes are *scripted*, not live: ``eval/scripted/scripts.json``
holds hand-written responses of a well-behaved model, one script per
task in ``eval/tasks.json``. This script plays each through the real
harness (same agent settings, tools and system prompt as a live run)
with a ScriptedModel wrapped in a RecordingModel, saves one cassette
per task to ``eval/scripted/cassettes/<task id>.json`` labelled
``"source": "scripted"``, and then creates ``eval/scripted/baseline.json``
by running the real CLI in replay mode with ``--baseline``.

What the replay gate checks: that the runtime, the tools and the
graders still produce the recorded behaviour. A change to what the
model is sent (messages, tool specs, system prompt) fails strict
replay; a change in tool output or grading changes pass counts. It
says nothing about the quality of any real model.

Usage, from the repository root:  python eval/record_scripted.py
Re-run it after an intended change to tool specs, prompts or tasks.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from handwritten_agent_runtime.harness import load_tasks, main, run_suite
from handwritten_agent_runtime.models import RecordingModel, ScriptedModel

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "tasks.json"
SCRIPTS = ROOT / "scripted" / "scripts.json"
CASSETTES = ROOT / "scripted" / "cassettes"
BASELINE = ROOT / "scripted" / "baseline.json"
META = {
    "source": "scripted",
    "note": "Responses are hand-written (eval/scripted/scripts.json), "
    "not model output. Recorded by eval/record_scripted.py.",
}


def record() -> int:
    tasks, system_prompt = load_tasks(TASKS)
    scripts = json.loads(SCRIPTS.read_text(encoding="utf-8"))
    missing = [t["id"] for t in tasks if t["id"] not in scripts]
    if missing:
        print(f"no script for task(s): {missing}", file=sys.stderr)
        return 2
    recorders: dict[str, RecordingModel] = {}

    def factory(task: dict) -> RecordingModel:
        recorder = RecordingModel(ScriptedModel(list(scripts[task["id"]])), meta=META)
        recorders[task["id"]] = recorder
        return recorder

    suite = run_suite(tasks, factory, runs=1, system_prompt=system_prompt)
    failing = [
        t.task_id
        for t in suite.tasks
        if not t.graded_runs or t.passed_runs != t.graded_runs
    ]
    if failing:
        print(f"scripted runs do not pass their graders: {failing}", file=sys.stderr)
        return 1
    CASSETTES.mkdir(parents=True, exist_ok=True)
    for stale in CASSETTES.glob("*.json"):
        stale.unlink()
    for task_id, recorder in recorders.items():
        recorder.save(CASSETTES / f"{task_id}.json")
    print(f"recorded {len(recorders)} scripted cassette(s) to {CASSETTES}")
    scratch = ROOT / "scripted" / ".last-run"
    scratch.mkdir(exist_ok=True)
    # relative paths keep machine-specific directories out of the
    # committed baseline
    return main(
        [
            "--tasks", os.path.relpath(TASKS),
            "--replay", os.path.relpath(CASSETTES),
            "--runs", "1",
            "--baseline",
            "--baseline-file", os.path.relpath(BASELINE),
            "--results", os.path.relpath(scratch / "results.json"),
            "--report", os.path.relpath(scratch / "report.md"),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(record())
