"""Caller hooks and model quirks must not break the run or its
checkpoint."""

from __future__ import annotations

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry, load_checkpoint
from handwritten_agent_runtime.tools import build_registry


def test_raising_required_points_callable_does_not_crash_the_run():
    def required(corpus):
        return [1 / 0]

    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        "2",
    ]
    agent = Agent(model=ScriptedModel(script), registry=build_registry())
    result = agent.run("q", required_points=required)
    assert result.stop_reason == "final_answer"
    assert result.coverage_report is None
    check = [e for e in result.trace if e.kind == "grounding_check"][-1]
    assert check.status == "error"
    assert "ZeroDivisionError" in check.detail
    assert "not checked" in check.detail


def _approval_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(approval_required=True)
    def pay(amount: int) -> str:
        """Pay."""
        return "paid"

    return registry


def test_duplicate_call_ids_in_one_turn_still_give_a_loadable_checkpoint(tmp_path):
    ckpt = tmp_path / "run.json"
    script = [
        {
            "tool_calls": [
                {"id": "dup", "name": "pay", "arguments": {"amount": 1}},
                {"id": "dup", "name": "pay", "arguments": {"amount": 2}},
            ]
        }
    ]
    agent = Agent(
        model=ScriptedModel(script), registry=_approval_registry(), checkpoint_path=ckpt
    )
    result = agent.run("pay twice")
    assert result.stop_reason == "awaiting_approval"
    ids = [c.id for c in result.pending_calls]
    assert len(set(ids)) == 2
    assert ids[0] == "dup"
    load_checkpoint(ckpt)  # must not raise
    assert any(e.kind == "tool_call_ids" for e in result.trace)


def test_call_id_reused_from_an_earlier_turn_is_replaced():
    script = [
        {"tool_calls": [{"id": "c", "name": "calculator", "arguments": {"expression": "1"}}]},
        {"tool_calls": [{"id": "c", "name": "calculator", "arguments": {"expression": "2"}}]},
        "done",
    ]
    result = Agent(model=ScriptedModel(script), registry=build_registry()).run("q")
    ids = [c.id for m in result.messages if m.role == "assistant" for c in m.tool_calls]
    assert ids == ["c", "c~1"]
    tool_ids = [m.tool_call_id for m in result.messages if m.role == "tool"]
    assert tool_ids == ids


def test_grounding_retry_on_the_last_step_returns_the_answer_with_its_report():
    script = [
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "6*7"}}]},
        "It costs 999 JPY.",
    ]
    agent = Agent(model=ScriptedModel(script), registry=build_registry(), max_steps=2)
    result = agent.run("q", grounding="retry")
    assert result.stop_reason == "final_answer"
    assert result.answer == "It costs 999 JPY."
    assert result.grounding_report is not None
    assert [c.text for c in result.grounding_report.ungrounded] == ["999 JPY"]
    assert any(e.data.get("rewrite_skipped") for e in result.trace)
