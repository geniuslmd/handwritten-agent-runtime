"""Seeded fuzz tests (stdlib ``random`` only, no hypothesis).

The invariant under test is never "the result is right" — it is
"nothing crashes outside the documented error channels":

- calculator: every generated string either returns a string that
  parses as a float, or raises ValueError / ArithmeticError (the
  tool's documented errors). No other exception type may escape, and
  hostile fragments (dunders, attribute access, huge exponents) must
  never execute anything.
- schema validator: random values against random schemas always
  produce a list of error strings, never an exception.
- claim extraction / grounding / coverage: random text blobs never
  crash the extractors or the checkers.

Everything is seeded, so a failure reproduces exactly.
"""

from __future__ import annotations

import random

import pytest

from handwritten_agent_runtime.grounding import check_coverage, check_grounding, extract_claims
from handwritten_agent_runtime.tools import calculator
from handwritten_agent_runtime.validation import validate_value

# calculator ---------------------------------------------------------------------

_CALC_FRAGMENTS = [
    "1", "2.5", "0", "999999999999", "(", ")", "+", "-", "*", "/", "//",
    "%", "**", "**1001", "**999", "sqrt(", "log(", "sin(", "floor(",
    "pi", "e", "x", "os", "__import__", "eval", "open", ".system",
    "().__class__", "'", '"', " ", "1e308", "1e-308", "9" * 40,
    "\t", "🚀", "あ", ",", "[", "]", "{", "}", "=", "<", ">", "if",
    "else", "lambda", ":", ";", "\\", "\n",
]

CLEAN_ERRORS = (ValueError, ArithmeticError)


def _random_expression(rng: random.Random) -> str:
    parts = [rng.choice(_CALC_FRAGMENTS) for _ in range(rng.randint(1, 14))]
    return "".join(parts)


def test_calculator_fuzz_never_crashes_outside_error_channels():
    rng = random.Random(20261209)
    cases = [_random_expression(rng) for _ in range(2500)]
    # structured hostility: deep nesting, unary chains, digit floods
    cases += ["(" * n + "1+1" + ")" * n for n in (50, 200, 600)]
    cases += ["-" * n + "1" for n in (50, 400)]
    cases += ["1+(" * n + "1" + ")" * n for n in (50, 300)]
    cases += ["9" * 5000, "2**2**2**2", "0**-1", "1/0", "log(0)"]
    for expression in cases:
        try:
            result = calculator(expression)
        except CLEAN_ERRORS:
            continue
        except Exception as exc:  # noqa: BLE001 — the fuzz invariant itself
            pytest.fail(
                f"calculator({expression!r}) raised undocumented "
                f"{type(exc).__name__}: {exc}"
            )
        assert isinstance(result, str)
        float(result)  # the result string must be a plain number


# schema validator ---------------------------------------------------------------

_SCALARS = [None, True, False, 0, 1, -3, 2.5, "abc", "", "x" * 30]


def _random_value(rng: random.Random, depth: int = 0):
    if depth >= 3 or rng.random() < 0.55:
        return rng.choice(_SCALARS)
    if rng.random() < 0.5:
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = ["a", "b", "lines", "n"]
    return {
        rng.choice(keys): _random_value(rng, depth + 1)
        for _ in range(rng.randint(0, 3))
    }


def _random_schema(rng: random.Random, depth: int = 0) -> dict:
    schema: dict = {}
    if rng.random() < 0.6:
        schema["type"] = rng.choice(
            ["string", "integer", "number", "boolean", "array", "object",
             "null", "nonsense-type"]
        )
    if rng.random() < 0.3:
        schema["enum"] = rng.sample(_SCALARS, k=rng.randint(1, 4))
    if rng.random() < 0.3:
        schema["minimum"] = rng.randint(-10, 10)
        schema["maximum"] = rng.randint(0, 20)
    if rng.random() < 0.2:
        schema["minLength"] = rng.randint(0, 5)
        schema["maxLength"] = rng.randint(0, 40)
    if rng.random() < 0.1:
        # deliberately mistyped bounds: guards must ignore, not crash
        schema["minLength"] = "not-an-int"
        schema["minimum"] = "not-a-number"
    if depth < 2 and rng.random() < 0.4:
        schema["properties"] = {
            k: _random_schema(rng, depth + 1) for k in ("a", "b", "lines")
        }
        schema["required"] = rng.sample(["a", "b", "lines"],
                                         k=rng.randint(0, 2))
    if depth < 2 and rng.random() < 0.3:
        schema["items"] = _random_schema(rng, depth + 1)
    if rng.random() < 0.1:
        schema["enum_from"] = "unresolved-binding"
    return schema


def test_validator_fuzz_always_returns_error_strings():
    rng = random.Random(4242)
    for _ in range(1500):
        value = _random_value(rng)
        schema = _random_schema(rng)
        errors = validate_value(value, schema)
        assert isinstance(errors, list)
        assert all(isinstance(e, str) for e in errors)


# claim extraction / grounding / coverage -----------------------------------------

_BLOB_TOKENS = [
    "丸ノ内線", "都営大江戸線", "線", "路線", "2500円", "16分", "7.78km",
    "JPY", "2,500", "minutes", "Meguro", "Line", "Yamanote Line",
    "Tokyo", "🚃", "あ", "漢", " ", "、", "。", "(", ")", "0", "9" * 12,
    "3.14159", "マイル", "％", "\n", "the", "Line", "Sengoku",
]


def test_grounding_fuzz_extractors_and_checkers_never_crash():
    rng = random.Random(777)
    for _ in range(1000):
        blob = "".join(
            rng.choice(_BLOB_TOKENS) for _ in range(rng.randint(1, 20))
        )
        claims = extract_claims(blob)
        assert isinstance(claims, list)
        report = check_grounding(blob, [blob])
        assert 0.0 <= report.rate <= 1.0
        assert report.total == len(report.claims)
        coverage = check_coverage(blob, ["丸ノ内線", "2500円", "x"])
        assert 0.0 <= coverage.rate <= 1.0
        assert sorted(coverage.present + coverage.missing) == sorted(
            coverage.required
        )
