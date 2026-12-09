# Eval report

- model: ollama/qwen2.5:3b-instruct
- created: 2026-12-09T07:48:23.526381+00:00
- runs per task: 3

## Results

| task | pass rate | passed/graded | infra failures | grounding rate |
|------|-----------|---------------|----------------|---------------|
| calc-1 | 100% | 3/3 | 0 | — |
| calc-2 | 100% | 3/3 | 0 | — |
| calc-3 | 100% | 3/3 | 0 | — |
| convert-1 | 100% | 3/3 | 0 | — |
| convert-2 | 100% | 3/3 | 0 | — |
| kb-1 | 100% | 3/3 | 0 | 100% |
| kb-2 | 100% | 3/3 | 0 | 100% |
| chain-1 | 100% | 3/3 | 0 | 100% |
| chain-2 | 67% | 2/3 | 0 | 100% |
| no-tool | 100% | 3/3 | 0 | — |
| **overall** | **97%** | **29/30** | | |

## Failure reasons

### chain-2
- answer_contains: answer is missing term(s): ['9.32']

## Baseline comparison

Baseline created from this run and saved to baseline.json; no comparison performed.
