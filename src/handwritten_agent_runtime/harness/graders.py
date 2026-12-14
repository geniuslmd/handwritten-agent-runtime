"""Graders: each takes a task's grader spec and a RunResult and
returns pass/fail with a reason. See the package docstring for the
list.
"""


from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..grounding import (
    GENERIC,
    GroundingConfig,
    Vocabulary,
    check_coverage,
    check_grounding,
    required_names,
    tool_corpus,
    tool_evidence,
    user_texts,
)
from ..grounding_rail import RAIL
from ..runtime import RunResult
from ..tools import calculator


@dataclass
class GradeResult:
    grader: str
    passed: bool
    reason: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grader": self.grader,
            "passed": self.passed,
            "reason": self.reason,
            "data": self.data,
        }


def _tool_calls_of(result: RunResult) -> list:
    return [
        call
        for m in result.messages
        if m.role == "assistant"
        for call in m.tool_calls
    ]


def _numbers_close(a: Any, b: Any) -> bool | None:
    """Float-tolerant comparison when both sides are numeric."""
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return None


def arg_matches(actual: Any, expected: Any) -> bool:
    """Match one argument value against a matcher (see module docstring)."""
    if isinstance(expected, dict) and len(expected) == 1:
        key = next(iter(expected))
        if key == "$expr_equals":
            if not isinstance(actual, str):
                return False
            try:
                value = float(calculator(actual))
            except Exception:
                return False
            return abs(value - float(expected[key])) < 1e-9
        if key == "$contains":
            return str(expected[key]) in str(actual)
        if key == "$regex":
            return re.search(str(expected[key]), str(actual)) is not None
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and arg_matches(actual[key], sub)
            for key, sub in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(arg_matches(a, e) for a, e in zip(actual, expected, strict=True))
    close = _numbers_close(actual, expected)
    if close is not None:
        return close
    return actual == expected


def _grade_answer_contains(spec: dict, result: RunResult) -> GradeResult:
    terms = [str(t) for t in spec.get("terms", [])]
    answer = result.answer or ""
    haystack = answer if spec.get("case_sensitive") else answer.lower()
    missing = [
        t for t in terms
        if (t if spec.get("case_sensitive") else t.lower()) not in haystack
    ]
    if missing:
        return GradeResult(
            "answer_contains", False,
            f"answer is missing term(s): {missing}",
        )
    return GradeResult("answer_contains", True, f"answer contains {terms}")


def _grade_answer_exact(spec: dict, result: RunResult) -> GradeResult:
    expected = str(spec.get("value", ""))
    actual = (result.answer or "").strip()
    if actual == expected.strip():
        return GradeResult("answer_exact", True, "answer matches exactly")
    return GradeResult(
        "answer_exact", False,
        f"answer {actual[:80]!r} != expected {expected.strip()[:80]!r}",
    )


def _grade_answer_regex(spec: dict, result: RunResult) -> GradeResult:
    pattern = str(spec.get("pattern", ""))
    if re.search(pattern, result.answer or ""):
        return GradeResult("answer_regex", True, f"answer matches /{pattern}/")
    return GradeResult(
        "answer_regex", False, f"answer does not match /{pattern}/"
    )


_ANSWER_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _extract_answer_numbers(text: str | None) -> list[float]:
    return [
        float(m.group(0).replace(",", ""))
        for m in _ANSWER_NUMBER_RE.finditer(text or "")
    ]


def _grade_answer_numeric(spec: dict, result: RunResult) -> GradeResult:
    expected = float(spec.get("value", 0))
    tolerance = float(spec.get("tolerance", 0.0))
    numbers = _extract_answer_numbers(result.answer)
    if not numbers:
        return GradeResult(
            "answer_numeric", False,
            f"answer contains no numbers (expected {expected} ± {tolerance})",
        )
    closest = min(numbers, key=lambda n: abs(n - expected))
    if abs(closest - expected) <= tolerance:
        return GradeResult(
            "answer_numeric", True,
            f"answer contains {closest}, within {tolerance} of {expected}",
        )
    return GradeResult(
        "answer_numeric", False,
        f"closest number in answer is {closest}, not within {tolerance} "
        f"of {expected} (numbers found: {numbers})",
    )


_VOCABULARIES: dict[str, Vocabulary] = {"generic": GENERIC, "rail": RAIL}


def _vocabulary(spec: dict) -> Vocabulary:
    name = spec.get("vocabulary", "generic")
    if name not in _VOCABULARIES:
        raise ValueError(
            f"unknown vocabulary {name!r}; known: {sorted(_VOCABULARIES)}"
        )
    return _VOCABULARIES[name]


def _grade_grounding_rate(spec: dict, result: RunResult) -> GradeResult:
    min_rate = float(spec.get("min_rate", 1.0))
    claim_types = spec.get("claim_types")
    config = GroundingConfig(
        vocabulary=_vocabulary(spec),
        kinds=None if claim_types is None else frozenset(claim_types),
    )
    report = check_grounding(
        result.answer,
        tool_evidence(result.messages),
        config,
        given=user_texts(result.messages),
    )
    data = {"rate": report.rate, "total": report.total,
            "grounded": len(report.grounded),
            "unverified": len(report.unverified)}
    if report.rate >= min_rate:
        return GradeResult(
            "grounding_rate", True,
            f"grounding rate {report.rate:.2f} "
            f"({len(report.grounded)}/{report.total} claims) "
            f">= min_rate {min_rate}",
            data=data,
        )
    ungrounded = ", ".join(c.text for c in report.ungrounded)
    return GradeResult(
        "grounding_rate", False,
        f"grounding rate {report.rate:.2f} "
        f"({len(report.grounded)}/{report.total} claims) "
        f"< min_rate {min_rate}; ungrounded: {ungrounded}",
        data=data,
    )


def _grade_coverage_rate(spec: dict, result: RunResult) -> GradeResult:
    min_rate = float(spec.get("min_rate", 1.0))
    if spec.get("required_from_tools"):
        vocabulary = _vocabulary(spec)
        if not vocabulary.names:
            raise ValueError(
                "required_from_tools needs a vocabulary with name kinds "
                f"({vocabulary.name!r} has none); set \"vocabulary\""
            )
        required = required_names(tool_corpus(result.messages), vocabulary)
    else:
        required = [str(p) for p in spec.get("required", [])]
    report = check_coverage(result.answer, required, _vocabulary(spec))
    data = {
        "rate": report.rate,
        "required": report.total,
        "present": len(report.present),
        "missing": list(report.missing),
    }
    if report.rate >= min_rate:
        return GradeResult(
            "coverage_rate", True,
            f"coverage rate {report.rate:.2f} "
            f"({len(report.present)}/{report.total} required points) "
            f">= min_rate {min_rate}",
            data=data,
        )
    return GradeResult(
        "coverage_rate", False,
        f"coverage rate {report.rate:.2f} "
        f"({len(report.present)}/{report.total} required points) "
        f"< min_rate {min_rate}; missing: {', '.join(report.missing)}",
        data=data,
    )


def _grade_tool_called(spec: dict, result: RunResult) -> GradeResult:
    name = str(spec.get("tool", ""))
    calls = [c for c in _tool_calls_of(result) if c.name == name]
    if spec.get("absent"):
        if calls:
            return GradeResult(
                "tool_called", False,
                f"tool {name} was called {len(calls)} time(s) but must not be",
            )
        return GradeResult("tool_called", True, f"tool {name} was not called")
    if not calls:
        called = sorted({c.name for c in _tool_calls_of(result)})
        return GradeResult(
            "tool_called", False,
            f"tool {name} was never called (called: {called or 'none'})",
        )
    matchers = spec.get("args")
    if not matchers:
        return GradeResult(
            "tool_called", True, f"tool {name} called {len(calls)} time(s)"
        )
    for call in calls:
        if all(
            key in call.arguments
            and arg_matches(call.arguments[key], matcher)
            for key, matcher in matchers.items()
        ):
            return GradeResult(
                "tool_called", True,
                f"tool {name} called with matching args {call.arguments}",
            )
    seen = [c.arguments for c in calls]
    return GradeResult(
        "tool_called", False,
        f"tool {name} called but no call matched args {matchers}; saw {seen}",
    )


def _grade_max_steps(spec: dict, result: RunResult) -> GradeResult:
    limit = int(spec.get("value", 0))
    if result.steps <= limit:
        return GradeResult(
            "max_steps", True, f"used {result.steps} step(s), limit {limit}"
        )
    return GradeResult(
        "max_steps", False, f"used {result.steps} step(s), limit {limit}"
    )


def _grade_no_tool_errors(spec: dict, result: RunResult) -> GradeResult:
    errors = [
        m.content[:100]
        for m in result.messages
        if m.role == "tool" and m.is_error
    ]
    if errors:
        return GradeResult(
            "no_tool_errors", False, f"tool error(s): {errors}"
        )
    return GradeResult("no_tool_errors", True, "no tool errors")


def _grade_no_tool_calls(spec: dict, result: RunResult) -> GradeResult:
    calls = _tool_calls_of(result)
    if calls:
        names = [c.name for c in calls]
        return GradeResult(
            "no_tool_calls", False, f"tools were called: {names}"
        )
    return GradeResult("no_tool_calls", True, "no tools called")


def _grade_stop_reason(spec: dict, result: RunResult) -> GradeResult:
    expected = str(spec.get("value", ""))
    if result.stop_reason == expected:
        return GradeResult(
            "stop_reason", True, f"stop_reason is {expected}"
        )
    return GradeResult(
        "stop_reason", False,
        f"stop_reason is {result.stop_reason}, expected {expected}",
    )


_GRADERS: dict[str, Callable[[dict, RunResult], GradeResult]] = {
    "answer_contains": _grade_answer_contains,
    "answer_exact": _grade_answer_exact,
    "answer_regex": _grade_answer_regex,
    "answer_numeric": _grade_answer_numeric,
    "grounding_rate": _grade_grounding_rate,
    "coverage_rate": _grade_coverage_rate,
    "tool_called": _grade_tool_called,
    "max_steps": _grade_max_steps,
    "no_tool_errors": _grade_no_tool_errors,
    "no_tool_calls": _grade_no_tool_calls,
    "stop_reason": _grade_stop_reason,
}


def grade_run(task: dict, result: RunResult) -> list[GradeResult]:
    """Apply every grader of ``task`` to one finished run."""
    grades = []
    for spec in task.get("graders", []):
        grader_type = spec.get("type", "")
        func = _GRADERS.get(grader_type)
        if func is None:
            grades.append(
                GradeResult(grader_type or "?", False,
                            f"unknown grader type: {grader_type!r}")
            )
            continue
        grades.append(func(spec, result))
    return grades
