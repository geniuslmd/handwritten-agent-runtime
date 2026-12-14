"""Grounding must not be fooled by numbers that are not evidence.

A number claim ("2040円") is grounded only by a tool-result number that
(1) rounds to the claim at the precision the claim was written with,
(2) is compatible in unit or context — a date, a length in metres or a
price in USD is not evidence for a fare in yen, and
(3) came from the tool, not from an error message and not from an echo
of the model's own arguments (a model can launder an invented number
through ``calculator("2040")``). A claim supported only by such an echo
is reported as *unverified*, not grounded.
"""

from __future__ import annotations

from handwritten_agent_runtime.grounding import (
    Evidence,
    check_grounding,
    tool_corpus,
    tool_evidence,
)
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, Message, ToolCall, ToolRegistry
from handwritten_agent_runtime.tools import build_registry


def _texts(report, bucket):
    return [c.text for c in getattr(report, bucket)]


def test_a_date_does_not_ground_a_fare():
    report = check_grounding("運賃は2040円です", ["updated 2026-12-01"])
    assert _texts(report, "ungrounded") == ["2040円"]
    report = check_grounding("所要は30分です", ["departs 10:30, arrives 11:05"])
    assert _texts(report, "ungrounded") == ["30分"]


def test_dates_are_recognised_without_swallowing_decimals_or_ranges():
    assert check_grounding("距離は1234.56kmです", ["1234.56 km"]).rate == 1.0
    assert check_grounding("1200円から1500円", ["fares: 1200-1500 JPY"]).rate == 1.0
    report = check_grounding("12分です", ["2026年12月1日 update"])
    assert _texts(report, "ungrounded") == ["12分"]


def test_a_different_unit_does_not_ground_a_claim():
    report = check_grounding("The budget is 4200円.", ["Total budget: 4200 USD"])
    assert _texts(report, "ungrounded") == ["4200円"]
    report = check_grounding("距離は980kmです", ["980 m = 0.98 km"])
    assert _texts(report, "ungrounded") == ["980km"]


def test_bare_and_keyed_tool_numbers_still_ground_claims():
    # calculator output has no unit; JSON keys give context
    assert check_grounding("合計は420円です", ["420"]).rate == 1.0
    report = check_grounding("The fare is 210 JPY.", ['{"fare": 210, "line": "x"}'])
    assert _texts(report, "grounded") == ["210 JPY"]
    report = check_grounding("It takes 12 minutes.", ['{"fare": 12, "minutes": 30}'])
    assert _texts(report, "ungrounded") == ["12 minutes"]


def test_rounding_tolerance_follows_the_claims_precision():
    corpus = ["5 km = 3.10686 mi"]
    assert check_grounding("about 3.11 miles", corpus).rate == 1.0
    assert check_grounding("about 3.1 miles", corpus).rate == 1.0
    assert check_grounding("about 3 miles", corpus).rate == 1.0
    # 3.12 is not a rounding of 3.10686 (the old ±1%/0.05 rule passed it)
    assert _texts(check_grounding("about 3.12 miles", corpus), "ungrounded") == [
        "3.12 miles"
    ]


def test_error_tool_messages_are_not_evidence():
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def fare(route: str) -> str:
        """Look up a fare."""
        raise ValueError(f"no fare data for {route}; last known fare 2500円 is stale")

    script = [
        {"tool_calls": [{"name": "fare", "arguments": {"route": "A-B"}}]},
        "The fare is 2500円.",
    ]
    result = Agent(model=ScriptedModel(script), registry=registry).run(
        "fare?", grounding="warn"
    )
    assert any(m.is_error and "2500円" in m.content for m in result.messages)
    assert tool_corpus(result.messages) == []
    assert _texts(result.grounding_report, "ungrounded") == ["2500円"]


def test_metres_echo_does_not_ground_a_fare():
    script = [
        {"tool_calls": [{"name": "unit_convert", "arguments": {
            "value": 980, "from_unit": "m", "to_unit": "km"}}]},
        "運賃は980円です",
    ]
    result = Agent(model=ScriptedModel(script), registry=build_registry()).run(
        "x", grounding="warn"
    )
    assert result.messages[2].content == "980 m = 0.98 km"
    assert _texts(result.grounding_report, "grounded") == []


def test_numbers_echoed_from_the_models_arguments_are_unverified():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "2040"}}]},
        "The fare is 2040円.",
    ]
    result = Agent(model=ScriptedModel(script), registry=build_registry()).run(
        "fare?", grounding="warn"
    )
    report = result.grounding_report
    assert _texts(report, "grounded") == []
    assert _texts(report, "unverified") == ["2040円"]


def test_restated_inputs_are_unverified_and_do_not_lower_the_rate():
    script = [
        {"tool_calls": [{"name": "unit_convert", "arguments": {
            "value": 5, "from_unit": "km", "to_unit": "mi"}}]},
        "5 km is 3.10686 miles.",
    ]
    result = Agent(model=ScriptedModel(script), registry=build_registry()).run(
        "5 km in miles?", grounding="warn"
    )
    report = result.grounding_report
    assert _texts(report, "grounded") == ["3.10686 miles"]
    assert _texts(report, "unverified") == ["5 km"]
    assert report.rate == 1.0


def test_tool_evidence_pairs_results_with_their_calls():
    messages = [
        Message("user", "q"),
        Message("assistant", "", [ToolCall("c1", "calculator", {"expression": "12 * 7"})]),
        Message("tool", "84", tool_call_id="c1"),
        Message("tool", "boom", tool_call_id="c1", is_error=True),
    ]
    (evidence,) = tool_evidence(messages)
    assert isinstance(evidence, Evidence)
    assert evidence.text == "84"
    assert evidence.echoed == {12.0, 7.0}
