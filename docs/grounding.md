# Anti-hallucination checks

Small models can call their tools correctly and still invent details
while summarizing (a rail line or fare no tool returned; see
`eval/results.md`). Four mechanisms, from both the precision and the
recall side. Code: `validation.py`, `grounding.py`, `grounding_rail.py`.

## 1. Dynamic enums

`validation.py`, `enum_from`: a string field's allowed values are bound
to values that actually appeared in this run's tool results, e.g. a
route's line names. An invented value fails validation and goes
through the normal correction loop.

## 2. Grounding

`run(..., grounding="warn" | "retry")`: verifiable claims are extracted
from the final answer and checked against the run's tool results.
`warn` records a report; `retry` feeds ungrounded claims back for one
rewrite (skipped when the run has no step left for it; the trace says
so).

What counts as a claim comes from a **vocabulary**. The default,
`GENERIC`, has quantity kinds for currencies (JPY, USD, EUR, GBP),
durations, distances and masses, with English and Japanese unit
spellings. Bare numbers are not claims: models legitimately restate
the question's numbers. Domains add their own kinds as plugins
(`Vocabulary.extended(...)`); `grounding_rail.py` adds Japanese and
English rail-line names for the travel example.

A number claim is grounded only if a tool number

- rounds to it at the precision the claim is written with ("3.11" and
  "3.1" for 3.10686, not "3.12");
- has the same unit or a JSON key of that kind, or no unit (a
  calculator result); dates, clock times and other units ("980 m") are
  never evidence;
- comes from a successful tool result and is not an echo of the
  model's own arguments to that call. Error messages are not evidence.

**Calculator laundering.** A unit-less number computed by a tool from
numeric inputs (`calculator("2000+40")` -> 2040) grounds a claim only if
every input number is itself known, from another tool result or from a
user message. A calculator vouches for arithmetic, not for premises: a
model cannot make up 2000 and 40, add them, and have "2040 JPY" counted
as grounded. Claims whose only support fails this rule, or an echo, are
reported as **unverified**.

In the rail plugin, English line names are checked through an alias
map (`"Meguro Line" -> "目黒線"`); names without an alias are also
**unverified**. Unverified claims are excluded from the grounding rate:
unknown is counted neither as right nor as wrong.

Tests: `tests/test_grounding.py`, `tests/test_grounding_evidence.py`,
`tests/test_grounding_vocabulary.py`, `tests/test_answer_quality.py`.

## 3. Coverage

`check_coverage`, `run(..., required_points=...)`: grounding measures
precision, so a model can "pass" by deleting whatever it cannot get
right (observed: two lines silently dropped). Required points (a list,
or a callable deriving them from tool results) that the answer omits
are reported, and fed back in `retry` mode together with the ungrounded
claims. `RunResult.answer_quality` combines both. If a caller's
`required_points` callable or vocabulary raises, the run does not
crash: the answer is accepted unchecked and the trace and event say so.

## 4. Graders

The eval harness has `grounding_rate` and `coverage_rate` graders built
on the same checks (see `docs/eval.md`).

## Limits

Grounding catches claims that appear nowhere in the tool results,
nothing more. It cannot detect a tool returning wrong data, a real name
attached to the wrong item, or (for English line names) the wrong
operator. A unit-less result carries no unit, so a known "2040"
supports "2040 JPY" and "2040 minutes" alike. Approximations coarser
than the written digits ("about 2000 yen" for 2040) are reported as
ungrounded. For coverage, the caller is responsible for the required
points being right.
