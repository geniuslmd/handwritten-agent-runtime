"""Live evaluation entry point (compatibility shim).

The Ollama suite is no longer judged by ad-hoc code in this file:
the tasks live in eval/tasks.json and are run and graded by the
formal harness (handwritten_agent_runtime.harness), which writes
eval/report.md and eval/harness_results.json and can gate on a
baseline. This shim forwards to it with the recommended run count
(see eval/results.md, "Re-running the live eval"). Run it from the
repository root.

Canonical usage:
    handwritten-agent-eval --runs 10 --baseline   # snapshot baseline
    handwritten-agent-eval --runs 10
"""

from __future__ import annotations

from handwritten_agent_runtime.harness import main

if __name__ == "__main__":
    raise SystemExit(main(["--runs", "10"]))
