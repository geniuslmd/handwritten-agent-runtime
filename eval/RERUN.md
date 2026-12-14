# Re-running the live eval

This procedure replaces the stale 29/30 (see `eval/results.md`) with a
run of the current tasks and graders. The archived run used
`ollama/qwen2.5:3b-instruct` (`eval/archive/2026-12-09-ollama/results.json`);
use the same tag.

## 1. Prerequisites

- Python 3.11+, git, and this repository at the commit to measure
  (`git status` clean).
- Ollama installed, serving on `http://127.0.0.1:11434` (the harness
  uses that address).

```sh
ollama serve &                      # skip if Ollama already runs as a service
ollama pull qwen2.5:3b-instruct
python -m venv .venv && .venv/bin/pip install ".[dev]"
.venv/bin/python -m pytest -q       # must pass before measuring
```

## 2. Run (from the repository root)

```sh
.venv/bin/handwritten-agent-eval --baseline
```

This makes one warm-up call (exit 2 at once if the model is
unreachable), then runs 10 tasks x 10 runs with
`--model qwen2.5:3b-instruct`, the default. Expect exit 0. Exit 2
means the run is not evidence (for example, more than 20% of runs
were infrastructure failures): fix the cause and re-run. Do not commit
an exit-2 run.

## 3. Commit these files

| file | what it is |
|---|---|
| `eval/harness_results.json` | every run: answer, grades, usage |
| `eval/report.md` | the Markdown report |
| `eval/baseline.json` | fingerprinted baseline: model, grader version, task hashes, pass counts |

```sh
git add eval/harness_results.json eval/report.md eval/baseline.json
```

## 4. Update the text, using numbers copied from `eval/report.md`

- `README.md`, "Status", the "Live eval" bullet: the new total
  (passed/graded out of 100), the date, "10 tasks x 10 runs"; remove
  "Stale".
- `README.ja.md`, "現状": the same bullet, in Japanese.
- `eval/results.md`, "Status of the numbers": add a row for the new run
  above the 29/30 row, and mark the 29/30 row "superseded".
- `eval/results.md`, "What the 29/30 was": add a short "Current run"
  section above it with the per-task table from `eval/report.md`.

Then run `.venv/bin/python -m pytest -q` again (the README tests check
the mirror) and commit.
