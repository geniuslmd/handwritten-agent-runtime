"""Live evaluation entry point (compatibility shim).

The Ollama suite is no longer judged by ad-hoc code in this file:
the tasks live in eval/tasks.json and are run and graded by the
formal harness (handwritten_agent_runtime.harness), which writes
eval/report.md and eval/harness_results.json and can gate on a
baseline. This shim forwards its arguments to it (see
eval/results.md, "Re-running the live eval"). Run it from the
repository root.

Canonical usage:
    handwritten-agent-eval --baseline   # 10 runs per task, snapshot baseline
    handwritten-agent-eval              # compare against it
"""

from __future__ import annotations

import sys

from handwritten_agent_runtime.harness import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
