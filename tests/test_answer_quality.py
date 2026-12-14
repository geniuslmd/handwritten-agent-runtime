"""Tests for the answer-quality pair: grounding (precision) and
coverage (recall), plus English claim extraction.

Coverage exists because of a measured failure mode: a model whose
summary failed the grounding check "fixed" it by *deleting* the
items it got wrong. Grounding alone cannot see a deletion; coverage
— did the answer mention everything it was required to mention —
can.

English claims: line names of the form "<Name> Line" are verified
through the config's alias map. No alias coverage means the claim is
*unverified* — a distinct bucket that is neither grounded nor
ungrounded and never counts toward the grounding rate.
"""

from __future__ import annotations

from handwritten_agent_runtime.grounding import (
    check_coverage,
    check_grounding,
    combined_quality,
)
from handwritten_agent_runtime.grounding_rail import (
    RAIL,
    extract_english_line_names,
    rail_config,
    required_line_names,
)
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry

LINES = ["JR山手線", "東京メトロ丸ノ内線", "都営新宿線", "都営大江戸線"]


def _station_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool()
    def station_lines(station: str) -> str:
        """List the rail lines serving a station."""
        return "\n".join(LINES)

    return registry


# coverage units ---------------------------------------------------------------


def test_coverage_reports_present_and_missing():
    answer = "使えるのは丸ノ内線と東京都営大江戸線です。"
    report = check_coverage(answer, LINES, RAIL)
    # 都営大江戸線 counts as present: it appears inside the
    # 東京都営大江戸線 variant the model wrote
    assert "東京メトロ丸ノ内線" in report.present  # via short form 丸ノ内線
    assert "都営大江戸線" in report.present
    assert report.missing == ["JR山手線", "都営新宿線"]
    assert report.rate == 0.5


def test_coverage_ascii_points_are_case_insensitive():
    report = check_coverage(
        "It ends with a Final Answer or a step budget.",
        ["final answer", "maximum number of steps"],
    )
    assert report.present == ["final answer"]
    assert report.missing == ["maximum number of steps"]


def test_coverage_empty_requirements_are_full():
    report = check_coverage("anything", [])
    assert report.rate == 1.0
    assert report.missing == []


def test_required_line_names_derives_from_corpus():
    corpus = ["新宿の路線: JR山手線、東京メトロ丸ノ内線", "運賃は2500円"]
    assert required_line_names(corpus) == ["JR山手線", "東京メトロ丸ノ内線"]


def test_combined_quality_dict_shape():
    grounding = check_grounding("副都心線が便利です。", ["丸ノ内線"], rail_config())
    coverage = check_coverage("丸ノ内線です。", ["丸ノ内線", "都営新宿線"], RAIL)
    data = combined_quality(grounding, coverage)
    assert data["grounding_rate"] == 0.0
    assert data["coverage_rate"] == 0.5
    assert data["missing"] == ["都営新宿線"]
    assert data["ungrounded"] == ["副都心線"]


# english claim extraction -------------------------------------------------------


def test_extract_english_line_names():
    text = (
        "Take the Yamanote Line to Shinjuku, then the Tokyo Metro "
        "Meguro Line. The Chuo Line is faster."
    )
    assert extract_english_line_names(text) == [
        "Yamanote Line",
        "Tokyo Metro Meguro Line",
        "Chuo Line",
    ]


def test_english_line_grounded_via_alias():
    config = rail_config({"Meguro Line": "目黒線"})
    corpus = ["東急目黒線が使えます"]
    report = check_grounding("The Meguro Line is convenient.", corpus, config)
    assert [c.text for c in report.grounded] == ["Meguro Line"]
    assert report.unverified == []
    assert report.rate == 1.0


def test_english_line_alias_strips_operator_prefix():
    # the name verifies through the alias; the (wrong) operator
    # prefix is a relational error this check does not judge
    config = rail_config({"Meguro Line": "目黒線"})
    corpus = ["東急目黒線が使えます"]
    report = check_grounding(
        "Ride the Tokyo Metro Meguro Line.", corpus, config
    )
    assert [c.text for c in report.grounded] == ["Tokyo Metro Meguro Line"]


def test_english_line_with_alias_but_absent_target_is_ungrounded():
    # the recorded travel-example failure: the line is not among the
    # ones the tools returned for this station at all
    config = rail_config({"Meguro Line": "目黒線"})
    corpus = ["新宿の路線: JR山手線、東京メトロ丸ノ内線、都営大江戸線"]
    report = check_grounding(
        "Take the Tokyo Metro Meguro Line.", corpus, config
    )
    assert [c.text for c in report.ungrounded] == ["Tokyo Metro Meguro Line"]
    assert report.unverified == []
    assert report.rate == 0.0


def test_english_line_without_alias_is_unverified_not_grounded():
    corpus = ["新宿の路線: JR山手線、東京メトロ丸ノ内線"]
    report = check_grounding(
        "The Tsuguba Express Sengoku Line is best.", corpus, rail_config()
    )
    # (name spelled as the model wrote it; no alias covers it)
    assert len(report.unverified) == 1
    assert report.grounded == []
    assert report.ungrounded == []
    # unverified claims do not move the rate either way
    assert report.rate == 1.0
    data = report.to_dict()
    assert data["unverified"][0]["kind"] == "line_en"


def test_english_numbers_jpy_and_minutes():
    corpus = ["運賃は2500円、所要時間は16分です"]
    report = check_grounding(
        "The fare is 2,500 JPY and it takes 16 minutes.", corpus
    )
    assert report.ungrounded == []
    assert report.total == 2
    bad = check_grounding("The fare is 9,999 JPY.", corpus)
    assert [c.text for c in bad.ungrounded] == ["9,999 JPY"]


# runtime integration ------------------------------------------------------------


def test_coverage_retry_feeds_back_omissions():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "東京メトロ丸ノ内線が便利です。",  # grounded, but drops 3 lines
        "JR山手線、東京メトロ丸ノ内線、都営新宿線、都営大江戸線が使えます。",
    ]
    model = ScriptedModel(script)
    agent = Agent(model=model, registry=_station_registry())
    result = agent.run(
        "新宿の路線は?", grounding="retry", required_points=LINES,
        grounding_config=rail_config(),
    )
    assert result.stop_reason == "final_answer"
    assert result.coverage_report is not None
    assert result.coverage_report.rate == 1.0
    assert result.coverage_report.missing == []
    feedback = [m.content for m in result.messages if m.role == "user"]
    assert any(
        "You omitted:" in text and "都営大江戸線" in text
        for text in feedback
    )
    checks = [e for e in result.trace if e.kind == "grounding_check"]
    assert len(checks) == 2
    assert checks[0].data["coverage"]["missing"] == [
        "JR山手線", "都営新宿線", "都営大江戸線",
    ]


def test_coverage_warn_records_without_rewrite():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "東京メトロ丸ノ内線が便利です。",
    ]
    model = ScriptedModel(script)
    agent = Agent(model=model, registry=_station_registry())
    result = agent.run(
        "新宿の路線は?", grounding="warn", required_points=LINES,
        grounding_config=rail_config(),
    )
    assert result.answer == "東京メトロ丸ノ内線が便利です。"
    assert result.coverage_report is not None
    assert result.coverage_report.missing == [
        "JR山手線", "都営新宿線", "都営大江戸線",
    ]
    assert len(model.calls) == 2  # no rewrite was requested


def test_coverage_callable_derives_required_points():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "JR山手線、東京メトロ丸ノ内線、都営新宿線、都営大江戸線です。",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_station_registry())
    result = agent.run(
        "新宿の路線は?",
        grounding="warn",
        grounding_config=rail_config(),
        required_points=lambda texts: required_line_names(texts),
    )
    assert result.coverage_report is not None
    assert result.coverage_report.rate == 1.0
    assert result.coverage_report.required == LINES


def test_deletion_after_grounding_feedback_is_caught_by_coverage():
    # Mirrors the recorded travel-example behaviour: the first answer
    # carries a name variant grounding rejects; the rewrite "fixes"
    # it by deleting the line. The single grounding rewrite is spent,
    # but the final coverage report must still show the deletion.
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "JR山手線、東京メトロ丸ノ内線、都営新宿線、東京都営大江戸線です。",
        "JR山手線、東京メトロ丸ノ内線、都営新宿線です。",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_station_registry())
    result = agent.run(
        "新宿の路線は?", grounding="retry", required_points=LINES,
        grounding_config=rail_config(),
    )
    assert result.grounding_report is not None
    assert result.grounding_report.ungrounded == []
    assert result.coverage_report is not None
    assert result.coverage_report.missing == ["都営大江戸線"]
    quality = result.answer_quality.to_dict()
    assert quality["grounding_rate"] == 1.0
    assert quality["coverage_rate"] == 0.75
    assert quality["missing"] == ["都営大江戸線"]
