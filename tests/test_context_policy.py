"""The context policy must trim without corrupting the conversation.

What a model sees after trimming has to be a valid conversation: the
system prompt and the task, followed by a contiguous, most-recent tail
in which every assistant tool call still has its tool result (and no
tool result is orphaned). Trimming is a view for the model call only:
the run's own history, and the grounding / dynamic-enum checks that
read it, keep everything.
"""

from __future__ import annotations

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import (
    Agent,
    Message,
    TokenBudgetContextPolicy,
    ToolCall,
    ToolRegistry,
)


def _call(call_id: str) -> ToolCall:
    return ToolCall(call_id, "lookup", {"key": call_id})


def _assert_well_formed(kept: list[Message]) -> None:
    """Every tool result follows its call; every call has its result."""
    open_calls: set[str] = set()
    for m in kept:
        if m.role == "assistant":
            assert not open_calls, f"calls {open_calls} lost their results"
            open_calls = {c.id for c in m.tool_calls}
        elif m.role == "tool":
            assert m.tool_call_id in open_calls, (
                f"orphaned tool result {m.tool_call_id}"
            )
            open_calls.discard(m.tool_call_id)
        else:
            assert not open_calls, f"calls {open_calls} lost their results"
    assert not open_calls


def _history() -> list[Message]:
    return [
        Message("system", "s"),
        Message("user", "the task " * 4),
        Message("assistant", "", [_call("c1")]),
        Message("tool", "X" * 400, tool_call_id="c1"),
        Message("assistant", "", [_call("c2"), _call("c3")]),
        Message("tool", "small", tool_call_id="c2"),
        Message("tool", "Y" * 120, tool_call_id="c3"),
        Message("assistant", "ok"),
        Message("user", "next"),
    ]


def test_trim_keeps_tool_calls_with_their_results():
    history = _history()
    for budget in range(1, 200, 3):
        kept, dropped = TokenBudgetContextPolicy(budget).apply(history)
        _assert_well_formed(kept)
        assert dropped == len(history) - len(kept)


def test_trim_keeps_a_contiguous_tail_and_pins_the_task():
    history = _history()
    kept, dropped = TokenBudgetContextPolicy(40).apply(history)
    assert dropped > 0
    assert kept[0] is history[0]  # system
    assert kept[1] is history[1]  # the task message is pinned
    tail = kept[2:]
    # the rest is exactly the newest len(tail) messages, in order
    assert tail == history[len(history) - len(tail):]
    # the oversized c1 result was not kept while older messages survived
    assert all(m.tool_call_id != "c1" for m in kept)


def test_trim_never_splits_the_newest_tool_turn():
    history = _history()[:7]  # ends with the c2/c3 tool results
    kept, _ = TokenBudgetContextPolicy(1).apply(history)
    _assert_well_formed(kept)
    assert [m.tool_call_id for m in kept if m.role == "tool"] == ["c2", "c3"]


def test_grounding_and_history_survive_trimming():
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def fare(route: str) -> str:
        """Look up a fare."""
        return f"fare for {route}: 2500円 " + "padding " * 60

    @registry.tool(read_only=True)
    def filler(n: int) -> str:
        """Produce filler text."""
        return "filler " * 80

    script = [
        {"tool_calls": [{"name": "fare", "arguments": {"route": "A-B"}}]},
        {"tool_calls": [{"name": "filler", "arguments": {"n": 1}}]},
        {"tool_calls": [{"name": "filler", "arguments": {"n": 2}}]},
        "The fare is 2500円.",
    ]
    model = ScriptedModel(script)
    result = Agent(
        model=model,
        registry=registry,
        context_policy=TokenBudgetContextPolicy(max_estimated_tokens=150),
    ).run("What is the fare from A to B?", grounding="warn")
    assert any(e.kind == "context_trimmed" for e in result.trace)
    # the model's last view no longer contained the fare result ...
    assert not any("2500円" in m.content for m in model.calls[-1])
    # ... but the run's history still does, and grounding used it
    assert any("2500円" in m.content for m in result.messages)
    assert result.grounding_report is not None
    assert result.grounding_report.ungrounded == []
    assert [c.text for c in result.grounding_report.grounded] == ["2500円"]
