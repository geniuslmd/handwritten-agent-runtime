"""RunOptions: one options object instead of nine copy-pasted kwargs."""

from __future__ import annotations

import pytest

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, RunOptions
from handwritten_agent_runtime.tools import build_registry

SCRIPT = [
    {"tool_calls": [{"name": "calculator", "arguments": {"expression": "6 * 7"}}]},
    "It costs 999 JPY.",
]


def _agent() -> Agent:
    return Agent(model=ScriptedModel(list(SCRIPT)), registry=build_registry())


def test_options_object_and_keyword_form_are_equivalent():
    by_object = _agent().run("q", options=RunOptions(grounding="warn"))
    by_keyword = _agent().run("q", grounding="warn")
    for result in (by_object, by_keyword):
        assert result.grounding_report is not None
        assert [c.text for c in result.grounding_report.ungrounded] == ["999 JPY"]


def test_keywords_override_the_options_object():
    result = _agent().run("q", options=RunOptions(grounding="warn"), grounding="off")
    assert result.grounding_report is None


def test_unknown_option_is_a_type_error():
    with pytest.raises(TypeError):
        _agent().run("q", grounding_mode="warn")


def test_invalid_options_fail_at_construction():
    with pytest.raises(ValueError):
        RunOptions(grounding="loud")
    with pytest.raises(ValueError):
        RunOptions(max_duration_s=0)
