# Eval report

- model: ollama/qwen2.5:3b-instruct
- created: 2026-12-14T09:03:32.954888+00:00
- runs per task: 10
- graded runs: 100/100 (infrastructure failures: 0)

## Results

| task | pass rate | passed/graded | infra failures | grounding rate | avg tokens (est) |
|------|-----------|---------------|----------------|---------------|---------------|
| calc-1 | 100% | 10/10 | 0 | — | 217 |
| calc-2 | 100% | 10/10 | 0 | — | 226 |
| calc-3 | 100% | 10/10 | 0 | — | 217 |
| convert-1 | 100% | 10/10 | 0 | — | 239 |
| convert-2 | 100% | 10/10 | 0 | — | 248 |
| kb-1 | 80% | 8/10 | 0 | 100% | 402 |
| kb-2 | 100% | 10/10 | 0 | 100% | 449 |
| chain-1 | 90% | 9/10 | 0 | 90% | 313 |
| chain-2 | 100% | 10/10 | 0 | 100% | 501 |
| no-tool | 100% | 10/10 | 0 | — | 111 |
| **overall** | **97%** | **97/100** | | | |

## Failure reasons

### kb-1
- coverage_rate: coverage rate 0.00 (0/2 required points) < min_rate 0.5; missing: final answer, maximum number of steps (x2)

### chain-1
- tool_called: tool unit_convert was never called (called: ['calculator'])
- grounding_rate: grounding rate 0.00 (0/2 claims) < min_rate 0.8; ungrounded: 5 kilometers

## Baseline comparison

Baseline created from this run and saved to baseline.json; no comparison performed.
