# Re-running the live eval

This procedure replaces the committed live baseline (see
`eval/results.md`) with a run of the current code, tasks and graders.
The committed runs used `ollama/qwen2.5:3b-instruct`; use the same tag,
or the gate refuses the comparison. Re-measure whenever
`tests/test_baseline_freshness.py` fails (the grading code changed) or
the runtime changed in a way the number should cover.

## 1. Prerequisites

- Python 3.11+, git, and this repository at the commit to measure
  (`git status` clean). Install it editable (below): the harness
  records the commit only when the package runs from the git
  checkout, and the report and results then show it with
  `measured_tree_dirty: false`.
- Ollama installed, serving on `http://127.0.0.1:11434` (the harness
  uses that address).

```sh
ollama serve &                      # skip if Ollama already runs as a service
ollama pull qwen2.5:3b-instruct
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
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
| `eval/harness_results.json` | per run: pass flag, stop reason, steps, grades with reasons, grounding rate, estimated tokens, answer (first 2000 characters), tool calls with arguments; at the top: grader version, `measured_at_commit`, and the environment (Ollama version, model digest, sampling options). See `docs/eval.md`. |
| `eval/report.md` | the Markdown report |
| `eval/baseline.json` | fingerprinted baseline: model, grader version, task hashes, pass counts |

```sh
git add eval/harness_results.json eval/report.md eval/baseline.json
```

## 4. Update the text, using numbers copied from `eval/report.md`

- `README.md`, "Status", the "Live eval" bullet: the new total
  (passed/graded), the date, the task and run counts, and "measured
  at commit <short sha>" (`measured_at_commit` in `eval/baseline.json`).
- `README.ja.md`, "現状": the same bullet, in Japanese.
- `eval/results.md`, "Status of the numbers": add a row for the new run
  at the top, and mark the previous current row "Superseded by the
  <date> run".
- `eval/results.md`, "Current run": replace the per-task table and the
  failure reasons with the ones from `eval/report.md`, and keep the
  previous run's total in its (now superseded) status row.

Then run `.venv/bin/python -m pytest -q` again (the README tests check
the mirror) and commit.
