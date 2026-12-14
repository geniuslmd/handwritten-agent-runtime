"""The CI eval gate: replay the scripted cassettes against the baseline.

The cassettes are scripted (hand-written responses played through the
real runtime by eval/record_scripted.py), not live model output. This
test is the same command CI runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from handwritten_agent_runtime.harness import load_tasks, main

ROOT = Path(__file__).resolve().parents[1]
CASSETTES = ROOT / "eval" / "scripted" / "cassettes"


def test_every_task_has_a_scripted_cassette():
    tasks, _ = load_tasks(ROOT / "eval" / "tasks.json")
    assert sorted(p.stem for p in CASSETTES.glob("*.json")) == sorted(t["id"] for t in tasks)
    for path in CASSETTES.glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        assert meta["source"] == "scripted"


def test_scripted_replay_gate_passes(tmp_path):
    code = main(
        [
            "--tasks", str(ROOT / "eval" / "tasks.json"),
            "--replay", str(CASSETTES),
            "--runs", "1",
            "--baseline-file", str(ROOT / "eval" / "scripted" / "baseline.json"),
            "--results", str(tmp_path / "results.json"),
            "--report", str(tmp_path / "report.md"),
        ]
    )
    assert code == 0, (
        "the scripted gate failed; if the change under src/ was intended, "
        "re-create the baseline with `python eval/record_scripted.py`\n"
        + (tmp_path / "report.md").read_text(encoding="utf-8")
    )
