"""The committed baselines were graded by the grading code in this
checkout.

A baseline is a measurement: pass counts graded by a specific version
of the grading code (``grader_version``, a hash of the files in
``harness/gate.py`` ``GRADER_SOURCES``). If those files change, the
committed counts no longer say what the current graders would give,
and the gate refuses the baseline (exit 2). These tests make that
visible in the change that causes it: editing a grader fails here
until the baseline is re-measured (live: eval/RERUN.md; scripted:
python eval/record_scripted.py). Edits to the loop, checkpoints or the
CLI do not change the hash.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from handwritten_agent_runtime.harness import grader_version

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "baseline", ["eval/baseline.json", "eval/scripted/baseline.json"]
)
def test_the_committed_baseline_matches_the_current_grading_code(baseline):
    data = json.loads((ROOT / baseline).read_text(encoding="utf-8"))
    assert data["grader_version"] == grader_version(), (
        f"{baseline} was graded by other grading code; re-measure it "
        "(eval/RERUN.md for the live baseline, "
        "`python eval/record_scripted.py` for the scripted one)"
    )


@pytest.mark.parametrize(
    "baseline", ["eval/baseline.json", "eval/scripted/baseline.json"]
)
def test_the_committed_baseline_records_the_commit_it_was_measured_at(baseline):
    data = json.loads((ROOT / baseline).read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", data["measured_at_commit"])
    assert data["measured_tree_dirty"] in (True, False, None)


@pytest.mark.parametrize("doc", ["README.md", "README.ja.md", "eval/results.md"])
def test_the_docs_quote_the_committed_live_baseline(doc):
    """The live number and the commit it was measured at, as the docs
    state them, are the ones in eval/baseline.json."""
    data = json.loads((ROOT / "eval" / "baseline.json").read_text(encoding="utf-8"))
    passed = sum(t["passed"] for t in data["tasks"].values())
    graded = sum(t["graded"] for t in data["tasks"].values())
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert f"{passed}/{graded}" in text
    assert data["measured_at_commit"][:7] in text
