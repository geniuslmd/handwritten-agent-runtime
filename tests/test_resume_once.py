"""A checkpoint is resumed at most once, and every explicit denial holds.

Resuming executes the pending tool calls. If the same checkpoint could
be resumed twice, an approved ``pay`` would run twice. The checkpoint
is therefore claimed atomically (renamed aside) before anything in it
executes; a second resume is refused.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, CheckpointError, ToolRegistry


def _registry(paid: list[int], sent: list[str] | None = None) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(approval_required=True)
    def pay(amount: int) -> str:
        """Pay an amount (requires approval)."""
        paid.append(amount)
        return "paid"

    @registry.tool
    def send(text: str) -> str:
        """Send a message (no approval required)."""
        if sent is not None:
            sent.append(text)
        return "sent"

    return registry


def _paused(tmp_path: Path, paid: list[int], calls=None) -> Path:
    ckpt = tmp_path / "run.json"
    calls = calls or [{"id": "c1", "name": "pay", "arguments": {"amount": 5}}]
    agent = Agent(
        model=ScriptedModel([{"tool_calls": calls}]),
        registry=_registry(paid),
        checkpoint_path=ckpt,
    )
    assert agent.run("pay").stop_reason == "awaiting_approval"
    return ckpt


def test_second_resume_of_the_same_checkpoint_is_refused(tmp_path):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    first = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    assert first.resume(ckpt, {"c1": True}).stop_reason == "final_answer"
    second = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    with pytest.raises(CheckpointError, match="already resumed"):
        second.resume(ckpt, {"c1": True})
    assert paid == [5]


def test_concurrent_resumes_execute_the_call_once(tmp_path):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    outcomes: list[str] = []
    barrier = threading.Barrier(4)

    def resume() -> None:
        agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
        barrier.wait()
        try:
            outcomes.append(agent.resume(ckpt, {"c1": True}).stop_reason)
        except CheckpointError:
            outcomes.append("refused")

    threads = [threading.Thread(target=resume) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert paid == [5]
    assert sorted(outcomes) == ["final_answer", "refused", "refused", "refused"]


def test_bad_decisions_do_not_consume_the_checkpoint(tmp_path):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    with pytest.raises(ValueError):
        agent.resume(ckpt, {"pay": True})  # keyed by name: rejected
    result = agent.resume(ckpt, {"c1": True})
    assert result.stop_reason == "final_answer"
    assert paid == [5]


def test_pausing_again_leaves_a_resumable_checkpoint(tmp_path):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    assert agent.resume(ckpt).stop_reason == "awaiting_approval"  # no decisions
    assert agent.resume(ckpt, {"c1": True}).stop_reason == "final_answer"
    assert paid == [5]


def test_a_new_pause_after_resume_is_a_new_resumable_checkpoint(tmp_path):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    script = [
        {"tool_calls": [{"id": "c2", "name": "pay", "arguments": {"amount": 7}}]},
        "done",
    ]
    agent = Agent(
        model=ScriptedModel(script), registry=_registry(paid), checkpoint_path=ckpt
    )
    assert agent.resume(ckpt, {"c1": True}).stop_reason == "awaiting_approval"
    fresh = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    assert fresh.resume(ckpt, {"c2": True}).stop_reason == "final_answer"
    assert paid == [5, 7]


def test_explicit_denial_of_a_non_gated_call_is_honoured(tmp_path):
    paid: list[int] = []
    sent: list[str] = []
    ckpt = _paused(
        tmp_path,
        paid,
        calls=[
            {"id": "c1", "name": "pay", "arguments": {"amount": 5}},
            {"id": "c2", "name": "send", "arguments": {"text": "x"}},
        ],
    )
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid, sent))
    result = agent.resume(ckpt, {"c1": True, "c2": False})
    assert paid == [5]
    assert sent == []
    denial = [m for m in result.messages if m.tool_call_id == "c2"][0]
    assert denial.is_error
    assert "denied" in denial.content
