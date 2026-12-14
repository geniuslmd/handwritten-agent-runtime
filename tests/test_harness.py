"""Tests for the eval harness (handwritten_agent_runtime/harness.py).

Every grader type gets a pass and a fail case against fabricated run
results. The runner is tested with ScriptedModel: a passing task, a
failing task with the right failure reasons, pass-rate computation
over mixed runs, infrastructure exclusion, and baseline regression
detection between two result sets.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from handwritten_agent_runtime.harness import (
    compare_suites,
    grade_run,
    load_baseline,
    render_report,
    run_suite,
    save_baseline,
)
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Message, RunResult, ToolCall

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_result(answer="done", stop="final_answer", steps=2, calls=None,
                tool_messages=None):
    messages: list[Message] = []
    if calls:
        messages.append(Message(role="assistant", tool_calls=calls))
    if tool_messages:
        messages.extend(tool_messages)
    if answer is not None:
        messages.append(Message(role="assistant", content=answer))
    return RunResult(
        answer=answer, stop_reason=stop, messages=messages, trace=[], steps=steps
    )


def grade_one(spec, result):
    grades = grade_run({"graders": [spec]}, result)
    assert len(grades) == 1
    return grades[0]


CALC_CALL = ToolCall(id="c1", name="calculator", arguments={"expression": "2 + 2"})


# grader units: each type, pass + fail -----------------------------------------


def test_grader_answer_contains():
    result = make_result(answer="The answer is 42.")
    assert grade_one({"type": "answer_contains", "terms": ["42"]}, result).passed
    failed = grade_one({"type": "answer_contains", "terms": ["43"]}, result)
    assert not failed.passed
    assert "43" in failed.reason


def test_grader_answer_exact():
    result = make_result(answer="  Paris \n")
    assert grade_one({"type": "answer_exact", "value": "Paris"}, result).passed
    assert not grade_one({"type": "answer_exact", "value": "London"}, result).passed


def test_grader_answer_regex():
    result = make_result(answer="total: 5541 yen")
    assert grade_one({"type": "answer_regex", "pattern": r"\d{4}"}, result).passed
    assert not grade_one(
        {"type": "answer_regex", "pattern": r"euros$"}, result
    ).passed


def test_grader_tool_called_basic_and_absent():
    result = make_result(calls=[CALC_CALL])
    assert grade_one({"type": "tool_called", "tool": "calculator"}, result).passed
    failed = grade_one({"type": "tool_called", "tool": "kb_search"}, result)
    assert not failed.passed
    assert "never called" in failed.reason
    assert grade_one(
        {"type": "tool_called", "tool": "kb_search", "absent": True}, result
    ).passed
    assert not grade_one(
        {"type": "tool_called", "tool": "calculator", "absent": True}, result
    ).passed


def test_grader_tool_called_arg_matchers():
    result = make_result(calls=[CALC_CALL])
    assert grade_one(
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": "2 + 2"}},
        result,
    ).passed
    # semantic matcher: the expression evaluates to 4
    assert grade_one(
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": {"$expr_equals": 4}}},
        result,
    ).passed
    failed = grade_one(
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": {"$expr_equals": 5}}},
        result,
    )
    assert not failed.passed
    assert "no call matched" in failed.reason
    # contains / regex matchers
    assert grade_one(
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": {"$contains": "+"}}},
        result,
    ).passed
    assert grade_one(
        {"type": "tool_called", "tool": "calculator",
         "args": {"expression": {"$regex": r"^\d"}}},
        result,
    ).passed


def test_grader_trajectory_checks():
    ok = make_result(steps=3)
    assert grade_one({"type": "max_steps", "value": 6}, ok).passed
    assert not grade_one({"type": "max_steps", "value": 2}, ok).passed
    assert grade_one({"type": "stop_reason", "value": "final_answer"}, ok).passed
    assert not grade_one({"type": "stop_reason", "value": "max_steps"}, ok).passed
    assert grade_one({"type": "no_tool_calls"}, ok).passed
    with_call = make_result(calls=[CALC_CALL])
    assert not grade_one({"type": "no_tool_calls"}, with_call).passed
    assert grade_one({"type": "no_tool_errors"}, with_call).passed
    errored = make_result(
        tool_messages=[
            Message(role="tool", content="error: boom", tool_call_id="c1",
                    is_error=True)
        ]
    )
    failed = grade_one({"type": "no_tool_errors"}, errored)
    assert not failed.passed
    assert "boom" in failed.reason


def test_grader_unknown_type_fails_with_reason():
    grade = grade_one({"type": "nonsense"}, make_result())
    assert not grade.passed
    assert "unknown grader" in grade.reason


# runner with ScriptedModel -------------------------------------------------------

PASS_TASK = {
    "id": "t-pass",
    "prompt": "What is 2 + 2?",
    "tools": ["calculator"],
    "graders": [
        {"type": "tool_called", "tool": "calculator"},
        {"type": "answer_contains", "terms": ["4"]},
    ],
}

FAIL_TASK = {
    "id": "t-fail",
    "prompt": "What is 2 + 2?",
    "tools": ["calculator"],
    "graders": [
        {"type": "tool_called", "tool": "calculator"},
        {"type": "answer_contains", "terms": ["4"]},
    ],
}


def _passing_model(task):
    return ScriptedModel(
        [
            {"tool_calls": [{"name": "calculator",
                             "arguments": {"expression": "2 + 2"}}]},
            "2 + 2 = 4",
        ]
    )


def _failing_model(task):
    return ScriptedModel(["I do not know."])


def test_runner_passing_task():
    suite = run_suite([PASS_TASK], _passing_model, runs=2, model_label="scripted")
    task = suite.tasks[0]
    assert task.pass_rate == 1.0
    assert task.passed_runs == 2
    assert task.failure_reasons == []


def test_runner_failing_task_reports_reasons():
    suite = run_suite([FAIL_TASK], _failing_model, runs=1, model_label="scripted")
    task = suite.tasks[0]
    assert task.pass_rate == 0.0
    reasons = " ".join(task.failure_reasons)
    assert "tool_called" in reasons
    assert "never called" in reasons
    assert "answer_contains" in reasons


def test_runner_mixed_runs_give_distribution():
    models = iter([_passing_model(None), _failing_model(None)])
    suite = run_suite(
        [PASS_TASK], lambda task: next(models), runs=2, model_label="scripted"
    )
    assert suite.tasks[0].pass_rate == 0.5


def test_runner_excludes_infra_failures():
    def dead_model(task):
        return ScriptedModel(["never"], fail_times=99)

    suite = run_suite(
        [PASS_TASK], dead_model, runs=2, model_label="scripted",
        agent_kwargs={"retry_backoff_s": 0},
    )
    task = suite.tasks[0]
    assert task.infra_runs == 2
    assert task.graded_runs == 0
    assert task.pass_rate is None  # excluded, not scored as 0


# baseline + regression gate ---------------------------------------------------------


def test_regression_detection_between_result_sets(tmp_path):
    good = run_suite([PASS_TASK], _passing_model, runs=5, model_label="scripted")
    baseline_path = tmp_path / "baseline.json"
    save_baseline(good, baseline_path)
    baseline = load_baseline(baseline_path)
    assert baseline["tasks"]["t-pass"]["pass_rate"] == 1.0

    bad = run_suite([PASS_TASK], _failing_model, runs=5, model_label="scripted")
    comparison = compare_suites(baseline, bad.to_dict())
    assert [e["task"] for e in comparison["regressions"]] == ["t-pass"]
    assert comparison["improvements"] == []

    comparison_back = compare_suites(bad.to_dict(), good.to_dict())
    assert [e["task"] for e in comparison_back["improvements"]] == ["t-pass"]
    assert comparison_back["regressions"] == []


def test_report_renders_rates_and_regressions():
    good = run_suite([PASS_TASK], _passing_model, runs=5, model_label="scripted")
    bad = run_suite([PASS_TASK], _failing_model, runs=5, model_label="scripted")
    comparison = compare_suites(good.to_dict(), bad.to_dict())
    report = render_report(bad, comparison=comparison)
    assert "t-pass" in report
    assert "Regressions" in report
    report_no_base = render_report(good)
    assert "No baseline" in report_no_base


def test_harness_cli_help_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "handwritten_agent_runtime.harness", "--help"],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT), timeout=60,
    )
    assert proc.returncode == 0
    assert "--baseline" in proc.stdout


def test_grader_answer_numeric():
    result = make_result(answer="5 km is 3.10686 miles.")
    # the chain-1 case: a correct unrounded value must pass against
    # the rounded expectation — exact-string matching scored it 0/3
    assert grade_one(
        {"type": "answer_numeric", "value": 3.11, "tolerance": 0.01}, result
    ).passed
    failed = grade_one(
        {"type": "answer_numeric", "value": 3.5, "tolerance": 0.01}, result
    )
    assert not failed.passed
    assert "3.10686" in failed.reason
    no_numbers = grade_one(
        {"type": "answer_numeric", "value": 3.11, "tolerance": 0.01},
        make_result(answer="no numbers at all"),
    )
    assert not no_numbers.passed
    assert "no numbers" in no_numbers.reason


def test_grader_grounding_rate():
    tool_messages = [
        Message(
            role="tool",
            content="lines: 東京メトロ丸ノ内線; fare 2500円",
            tool_call_id="c1",
        )
    ]
    grounded = make_result(
        answer="丸ノ内線で、運賃は2500円です。", tool_messages=tool_messages
    )
    grade = grade_one({"type": "grounding_rate", "min_rate": 0.8, "vocabulary": "rail"}, grounded)
    assert grade.passed
    assert grade.data["rate"] == 1.0
    fabricated = make_result(
        answer="東京メトロ副都心線が便利で、運賃は999円です。",
        tool_messages=tool_messages,
    )
    grade = grade_one({"type": "grounding_rate", "min_rate": 0.8, "vocabulary": "rail"}, fabricated)
    assert not grade.passed
    assert "副都心線" in grade.reason
    assert grade.data["rate"] == 0.0


def test_grader_coverage_rate_explicit_required():
    tool_messages = [
        Message(
            role="tool",
            content="docs: a final answer, a maximum number of steps",
            tool_call_id="c1",
        )
    ]
    spec = {
        "type": "coverage_rate",
        "min_rate": 0.5,
        "required": ["final answer", "maximum number of steps"],
    }
    full = make_result(
        answer="Stops are: a final answer and a maximum number of steps.",
        tool_messages=tool_messages,
    )
    grade = grade_one(spec, full)
    assert grade.passed
    assert grade.data["rate"] == 1.0
    assert grade.data["missing"] == []

    partial = make_result(
        answer="It stops at a final answer.",
        tool_messages=tool_messages,
    )
    grade = grade_one(
        {"type": "coverage_rate", "min_rate": 1.0,
         "required": ["final answer", "maximum number of steps"]},
        partial,
    )
    assert not grade.passed
    assert grade.data["rate"] == 0.5
    assert grade.data["missing"] == ["maximum number of steps"]
    assert "maximum number of steps" in grade.reason


def test_grader_coverage_rate_derived_from_tools():
    tool_messages = [
        Message(
            role="tool",
            content="新宿の路線: JR山手線、東京メトロ丸ノ内線、都営大江戸線",
            tool_call_id="c1",
        )
    ]
    spec = {"type": "coverage_rate", "min_rate": 1.0,
            "required_from_tools": True, "vocabulary": "rail"}
    complete = make_result(
        answer="JR山手線、東京メトロ丸ノ内線、都営大江戸線です。",
        tool_messages=tool_messages,
    )
    assert grade_one(spec, complete).passed
    dropped = make_result(
        answer="JR山手線と東京メトロ丸ノ内線です。",
        tool_messages=tool_messages,
    )
    grade = grade_one(spec, dropped)
    assert not grade.passed
    assert grade.data["missing"] == ["都営大江戸線"]


def test_required_from_tools_needs_a_vocabulary_with_names():
    result = make_result(answer="x", tool_messages=[])
    with pytest.raises(ValueError, match="name kinds"):
        grade_one(
            {"type": "coverage_rate", "required_from_tools": True}, result
        )
