"""Live evaluation entry point (compatibility shim).

The 10-question x 3-run Ollama suite is no longer judged by ad-hoc
code in this file: the tasks live in eval/tasks.json and are run and
graded by the formal harness (src/harness.py), which also writes
eval/report.md and eval/harness_results.json and can gate on a
baseline. This shim simply forwards to it with the standard settings.

Canonical usage:
    .venv/bin/python -m src.harness --runs 3
    .venv/bin/python -m src.harness --runs 3 --baseline   # snapshot baseline
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.harness import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--runs", "3"]))
