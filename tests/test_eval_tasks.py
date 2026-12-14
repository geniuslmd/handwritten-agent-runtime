"""The shipped eval tasks grade what they claim to grade.

Answer graders are applied to hand-written answers for the two tasks
whose expected values are computed quantities. A correct answer must
pass however it is rounded; a wrong chain or conversion must fail.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handwritten_agent_runtime.harness import grade_run
from handwritten_agent_runtime.runtime import Message, RunResult

TASKS = Path(__file__).resolve().parent.parent / "eval" / "tasks.json"


def _answer_graders(task_id: str) -> dict:
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))["tasks"]
    (task,) = [t for t in tasks if t["id"] == task_id]
    return {
        "graders": [g for g in task["graders"] if g["type"].startswith("answer_")]
    }


def _passes(task: dict, answer: str) -> bool:
    result = RunResult(
        answer=answer,
        stop_reason="final_answer",
        messages=[Message(role="assistant", content=answer)],
        trace=[],
        steps=2,
    )
    grades = grade_run(task, result)
    assert grades, "task has no answer graders"
    return all(g.passed for g in grades)


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("100°F is 37.8°C.", True),       # correct rounding (failed "37.7")
        ("100 F = 37.78 C", True),
        ("It is 37.7778 degrees Celsius.", True),
        ("About 37.7 °C.", True),          # one-decimal truncation
        ("About 38 °C.", False),           # too coarse
        ("100°F is 212°C.", False),
        ("100°F is 310.93 K.", False),
    ],
)
def test_convert_2_grades_by_value(answer, ok):
    assert _passes(_answer_graders("convert-2"), answer) is ok


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("The final number is 9.32.", True),
        ("3.10686 * 3 = 9.32058", True),
        ("3.11 * 3 = 9.33", True),         # intermediate rounded first
        ("About 9.3 miles.", True),
        ("5 * 3 = 15", False),             # multiplied the input
        ("8.04672 * 3 = 24.14", False),    # converted the wrong way
        ("5 km is 3.11 miles.", False),    # stopped before multiplying
    ],
)
def test_chain_2_grades_by_value(answer, ok):
    assert _passes(_answer_graders("chain-2"), answer) is ok
