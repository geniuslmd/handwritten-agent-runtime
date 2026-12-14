"""Live evaluation entry point (compatibility shim).

The 10-question x 3-run Ollama suite is no longer judged by ad-hoc
code in this file: the tasks live in eval/tasks.json and are run and
graded by the formal harness (handwritten_agent_runtime.harness), which
also writes eval/report.md and eval/harness_results.json and can gate
on a baseline. This shim simply forwards to it with the standard
settings. Run it from the repository root.

Canonical usage:
    handwritten-agent-eval --runs 3
    handwritten-agent-eval --runs 3 --baseline   # snapshot baseline
"""

from __future__ import annotations

from handwritten_agent_runtime.harness import main

if __name__ == "__main__":
    raise SystemExit(main(["--runs", "3"]))
