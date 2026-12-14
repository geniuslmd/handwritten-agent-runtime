"""Tests for the anti-hallucination measures:

- handwritten_agent_runtime/grounding.py — claim extraction and verification against the
  tool-result corpus (a fabricated rail line / fare must be flagged;
  a faithful summary must pass).
- The runtime's grounding modes — "warn" records the report without
  touching the answer; "retry" feeds ungrounded claims back once and
  the rewritten answer is re-checked.
- Dynamic enums (measure 1) at runtime level — a structured answer whose
  line field is bound to the values a tool actually returned: a
  fabricated line fails validation and is corrected through the
  existing feedback loop.
"""

from __future__ import annotations

from handwritten_agent_runtime.grounding import check_grounding
from handwritten_agent_runtime.grounding_rail import extract_line_names, rail_config
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry

RAIL = rail_config()

CORPUS = [
    "新宿の路線: JR山手線、東京メトロ丸ノ内線、都営大江戸線",
    "運賃は2500円、所要時間は16分、距離は7.78kmです",
]


def _station_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool()
    def station_lines(station: str) -> str:
        """List the rail lines serving a station."""
        return "JR山手線\n東京メトロ丸ノ内線\n都営大江戸線"

    return registry


# claim extraction / verification --------------------------------------------


def test_extract_line_names_skips_generic_route_word():
    names = extract_line_names("路線は丸ノ内線と都営大江戸線です")
    assert names == ["丸ノ内線", "都営大江戸線"]


def test_fabricated_line_and_fare_are_flagged():
    summary = (
        "丸ノ内線と東京メトロ副都心線が使えます。運賃は2500円ですが、"
        "別途999円かかります。所要は16分です。"
    )
    report = check_grounding(summary, CORPUS, RAIL)
    ungrounded = [c.text for c in report.ungrounded]
    assert "東京メトロ副都心線" in ungrounded
    assert any("999" in text for text in ungrounded)
    assert report.rate < 1.0
    grounded = [c.text for c in report.grounded]
    assert "丸ノ内線" in grounded
    assert any("2500" in text for text in grounded)


def test_faithful_summary_is_fully_grounded():
    summary = "丸ノ内線で16分、運賃は2500円、距離は7.78kmです。"
    report = check_grounding(summary, CORPUS, RAIL)
    assert report.ungrounded == []
    assert report.rate == 1.0
    assert report.total == 4  # line, minutes, fare, distance


def test_rounded_numbers_count_as_grounded():
    # the model rounding a returned value is not fabrication
    report = check_grounding("距離は7.8kmです。", CORPUS, RAIL)
    assert report.ungrounded == []


def test_report_dict_shape():
    report = check_grounding("東京メトロ副都心線が便利です。", CORPUS, RAIL)
    data = report.to_dict()
    assert data["total"] == 1
    assert data["grounded"] == 0
    assert data["rate"] == 0.0
    assert data["ungrounded"][0]["text"] == "東京メトロ副都心線"


# runtime integration ----------------------------------------------------------


def test_grounding_warn_records_report_and_keeps_answer():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "東京メトロ副都心線が便利です。",
    ]
    model = ScriptedModel(script)
    agent = Agent(model=model, registry=_station_registry())
    result = agent.run("新宿の路線は?", grounding="warn", grounding_config=RAIL)
    assert result.stop_reason == "final_answer"
    assert result.answer == "東京メトロ副都心線が便利です。"
    assert result.grounding_report is not None
    assert [c.text for c in result.grounding_report.ungrounded] == [
        "東京メトロ副都心線"
    ]
    assert any(e.kind == "grounding_check" for e in result.trace)
    assert len(model.calls) == 2  # no rewrite was requested


def test_grounding_retry_rewrites_and_rechecks():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "東京メトロ副都心線が便利です。",
        "東京メトロ丸ノ内線が便利です。",
    ]
    model = ScriptedModel(script)
    agent = Agent(model=model, registry=_station_registry())
    result = agent.run("新宿の路線は?", grounding="retry", grounding_config=RAIL)
    assert result.answer == "東京メトロ丸ノ内線が便利です。"
    assert result.grounding_report is not None
    assert result.grounding_report.ungrounded == []
    checks = [e for e in result.trace if e.kind == "grounding_check"]
    assert len(checks) == 2
    assert checks[0].status == "error"
    assert checks[1].status == "ok"
    feedback = [
        m.content for m in result.messages if m.role == "user"
    ]
    assert any(
        "副都心線" in text and "do not appear in the tool results" in text
        for text in feedback
    )
    assert len(model.calls) == 3


def test_grounding_off_by_default():
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        "東京メトロ副都心線が便利です。",
    ]
    agent = Agent(model=ScriptedModel(script), registry=_station_registry())
    result = agent.run("新宿の路線は?")
    assert result.grounding_report is None
    assert not any(e.kind == "grounding_check" for e in result.trace)


# dynamic enums at runtime level -------------------------------------------------


def test_dynamic_enum_blocks_fabricated_line_then_corrects():
    schema = {
        "type": "object",
        "required": ["lines"],
        "properties": {
            "lines": {
                "type": "array",
                "items": {"type": "string", "enum_from": "lines"},
            }
        },
    }
    script = [
        {"tool_calls": [{"name": "station_lines",
                         "arguments": {"station": "新宿"}}]},
        '{"lines": ["東京メトロ副都心線"]}',
        '{"lines": ["東京メトロ丸ノ内線"]}',
    ]
    model = ScriptedModel(script)
    agent = Agent(model=model, registry=_station_registry())
    result = agent.run(
        "新宿の路線をJSONで",
        output_schema=schema,
        enum_bindings={
            "lines": lambda texts: extract_line_names("\n".join(texts))
        },
    )
    assert result.stop_reason == "final_answer"
    assert result.output == {"lines": ["東京メトロ丸ノ内線"]}
    feedback = [
        m.content for m in result.messages if m.role == "user"
    ]
    assert any(
        "Validation errors" in text and "副都心線" in text
        for text in feedback
    )
