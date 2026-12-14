"""End-to-end test of examples/file_research.py with ScriptedModel:
the agent must search, read, and only then answer — across two
different documents — inside the jailed fixture workspace.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from handwritten_agent_runtime.models import ScriptedModel

EXAMPLE = (
    Path(__file__).resolve().parent.parent / "examples" / "file_research.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("file_research", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_file_research_scripted_demo(tmp_path):
    module = _load_example()
    root = module.create_fixture_workspace(tmp_path / "fixture")
    assert (root / "docs" / "budget.txt").exists()

    result = module.run_demo(ScriptedModel(list(module.SCRIPT)), root)
    assert result.stop_reason == "final_answer"
    assert result.answer is not None
    assert "4200" in result.answer
    assert "M2" in result.answer

    called = [
        call.name
        for m in result.messages
        if m.role == "assistant"
        for call in m.tool_calls
    ]
    assert called == ["search_files", "read_file", "search_files", "read_file"]
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert tool_messages and all(not m.is_error for m in tool_messages)
    # the search really surfaced the budget line from inside the jail
    assert any("Total budget: 4200 USD" in m.content for m in tool_messages)
