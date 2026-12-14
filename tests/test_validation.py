"""Tests for structured output validation (handwritten_agent_runtime/validation.py + the
runtime's output_schema feedback loop)."""

from __future__ import annotations

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent
from handwritten_agent_runtime.tools import build_registry
from handwritten_agent_runtime.validation import validate_output, validate_value

SCHEMA = {
    "type": "object",
    "required": ["city", "temp_c"],
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "temp_c": {"type": "number", "minimum": -50, "maximum": 60},
    },
}


# validator units -------------------------------------------------------------


def test_validator_accepts_valid_document():
    assert validate_value({"city": "Tokyo", "temp_c": 21}, SCHEMA) == []
    assert validate_value({"city": "Tokyo", "temp_c": 21, "extra": 1}, SCHEMA) == []


def test_validator_required_and_types():
    errors = validate_value({"city": "Tokyo"}, SCHEMA)
    assert any("temp_c" in e for e in errors)
    errors = validate_value({"city": 5, "temp_c": 21}, SCHEMA)
    assert any("city" in e and "string" in e for e in errors)


def test_validator_bool_is_not_an_integer():
    assert validate_value(True, {"type": "integer"}) != []
    assert validate_value(3, {"type": "integer"}) == []
    assert validate_value(3.5, {"type": "integer"}) != []
    assert validate_value(3.5, {"type": "number"}) == []


def test_validator_bounds_lengths_enums_and_nesting():
    assert validate_value(100, {"type": "number", "maximum": 60}) != []
    assert validate_value(-100, {"type": "number", "minimum": -50}) != []
    assert validate_value("x", {"type": "string", "minLength": 2}) != []
    assert validate_value("abcd", {"type": "string", "maxLength": 3}) != []
    assert validate_value("red", {"enum": ["red", "blue"]}) == []
    assert validate_value("green", {"enum": ["red", "blue"]}) != []
    nested = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"b": {"type": "integer", "minimum": 10}},
            }
        },
    }
    errors = validate_value({"a": {"b": 5}}, nested)
    assert errors and "$.a.b" in errors[0]
    items = {"type": "array", "items": {"type": "integer"}}
    assert validate_value([1, 2, 3], items) == []
    assert validate_value([1, "a"], items) != []


def test_validate_output_parses_then_validates():
    parsed, errors = validate_output('{"city": "Tokyo", "temp_c": 21}', SCHEMA)
    assert errors == []
    assert parsed == {"city": "Tokyo", "temp_c": 21}
    parsed, errors = validate_output("not json at all", SCHEMA)
    assert parsed is None
    assert errors and "not valid JSON" in errors[0]


# runtime integration -----------------------------------------------------------


def test_structured_output_valid_on_first_try():
    model = ScriptedModel(['{"city": "Tokyo", "temp_c": 21}'])
    result = Agent(model=model, registry=build_registry()).run(
        "weather?", output_schema=SCHEMA
    )
    assert result.stop_reason == "final_answer"
    assert result.output == {"city": "Tokyo", "temp_c": 21}
    assert result.validation_errors == []


def test_structured_output_invalid_then_corrected():
    model = ScriptedModel(
        ['{"city": "Tokyo"}', '{"city": "Tokyo", "temp_c": 21}']
    )
    result = Agent(model=model, registry=build_registry()).run(
        "weather?", output_schema=SCHEMA
    )
    assert result.stop_reason == "final_answer"
    assert result.output == {"city": "Tokyo", "temp_c": 21}
    # the model was told exactly what was wrong
    feedback = [
        m
        for m in result.messages
        if m.role == "user" and "Validation errors" in m.content
    ]
    assert len(feedback) == 1
    assert "temp_c" in feedback[0].content
    assert any(e.kind == "output_validation" for e in result.trace)


def test_structured_output_exhaustion_stops_with_errors():
    model = ScriptedModel(['{"city": 5}', '{"city": 5}', '{"city": 5}'])
    agent = Agent(model=model, registry=build_registry())
    result = agent.run("weather?", output_schema=SCHEMA)
    assert result.stop_reason == "output_validation_failed"
    assert result.answer is None
    assert result.output is None
    assert result.validation_errors
    assert any("city" in e for e in result.validation_errors)
    failures = [e for e in result.trace if e.kind == "output_validation"]
    assert len(failures) == 3  # initial answer + 2 retries, then stop


# dynamic enums (enum_from) -----------------------------------------------------


def test_resolve_enum_bindings_from_corpus():
    from handwritten_agent_runtime.validation import resolve_enum_bindings

    schema = {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "items": {"type": "string", "enum_from": "lines"},
            }
        },
    }
    resolved = resolve_enum_bindings(
        schema, {"lines": lambda texts: ["A線", "B線", "A線"]}, ["corpus"]
    )
    items = resolved["properties"]["lines"]["items"]
    assert items["enum"] == ["A線", "B線"]  # de-duplicated
    assert items["type"] == "string"  # other keys are kept
    assert "enum_from" not in items
    # the caller's schema is not mutated
    assert "enum_from" in schema["properties"]["lines"]["items"]


def test_resolve_enum_bindings_unknown_name_raises():
    import pytest

    from handwritten_agent_runtime.validation import resolve_enum_bindings

    with pytest.raises(ValueError):
        resolve_enum_bindings({"enum_from": "nope"}, {}, ["corpus"])


def test_unresolved_enum_from_is_a_validation_error():
    errors = validate_value("X線", {"type": "string", "enum_from": "lines"})
    assert errors and "not resolved" in errors[0]


def test_dynamic_enum_accepts_bound_value_rejects_fabricated():
    from handwritten_agent_runtime.validation import resolve_enum_bindings

    resolved = resolve_enum_bindings(
        {"type": "string", "enum_from": "lines"},
        {"lines": lambda texts: ["丸ノ内線"]},
        [],
    )
    assert validate_value("丸ノ内線", resolved) == []
    errors = validate_value("副都心線", resolved)
    assert errors and "not one of" in errors[0]
