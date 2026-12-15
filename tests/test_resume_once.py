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


def test_a_checkpoint_claimed_during_the_path_check_is_refused_cleanly(
    tmp_path, monkeypatch
):
    """Another resume claims the file between loading and the path
    check: that is "already resumed", not "not a checkpoint"."""
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    real_read_text = Path.read_text
    reads = {"n": 0}

    def racing_read_text(self, *args, **kwargs):
        if self == ckpt:
            reads["n"] += 1
            if reads["n"] == 2:  # the path check, right after loading
                self.rename(self.with_name(self.name + ".consumed-race"))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", racing_read_text)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid))
    with pytest.raises(CheckpointError, match="already resumed"):
        agent.resume(ckpt, {"c1": True})
    assert paid == []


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


# a claimed resume always leaves something to resume ----------------------


class _ModelDown:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def complete(self, messages, tools):
        raise self.exc


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("model is down"), KeyboardInterrupt()],
    ids=["model_error", "interrupt"],
)
def test_failure_after_approved_calls_ran_leaves_a_resumable_checkpoint(tmp_path, failure):
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    agent = Agent(model=_ModelDown(failure), registry=_registry(paid), retry_backoff_s=0)
    if isinstance(failure, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            agent.resume(ckpt, {"c1": True})
    else:
        assert agent.resume(ckpt, {"c1": True}).stop_reason == "model_error"
    assert paid == [5]
    assert ckpt.exists()  # a fresh checkpoint: pay answered, nothing pending

    again = Agent(model=ScriptedModel(["paid 5"]), registry=_registry(paid))
    result = again.resume(ckpt)
    assert result.stop_reason == "final_answer"
    assert paid == [5]  # the approved call did not run a second time
    tool_results = [m.content for m in result.messages if m.role == "tool"]
    assert tool_results == ["paid"]


def test_finished_run_removes_its_in_progress_checkpoint(tmp_path):
    paid: list[int] = []
    sent: list[str] = []
    ckpt = _paused(tmp_path, paid)
    script = [{"tool_calls": [{"name": "send", "arguments": {"text": "receipt"}}]}, "done"]
    agent = Agent(model=ScriptedModel(script), registry=_registry(paid, sent))
    assert agent.resume(ckpt, {"c1": True}).stop_reason == "final_answer"
    # nothing left that could replay the run (and send the receipt again)
    assert not ckpt.exists()
    assert sent == ["receipt"]


def test_model_error_in_a_fresh_checkpointed_run_is_resumable(tmp_path):
    sent: list[str] = []
    ckpt = tmp_path / "run.json"
    scripted = ScriptedModel([{"tool_calls": [{"name": "send", "arguments": {"text": "hi"}}]}])

    class FailsSecondCall:
        calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return scripted.complete(messages, tools)
            raise RuntimeError("model is down")

    first = Agent(
        model=FailsSecondCall(),
        registry=_registry([], sent),
        checkpoint_path=ckpt,
        retry_backoff_s=0,
    )
    assert first.run("send hi").stop_reason == "model_error"
    again = Agent(model=ScriptedModel(["sent"]), registry=_registry([], sent))
    assert again.resume(ckpt).stop_reason == "final_answer"
    assert sent == ["hi"]


def test_a_gated_call_never_runs_without_a_decision_even_if_now_ungated(tmp_path):
    """The resuming process registers pay without approval_required."""
    paid: list[int] = []
    ckpt = _paused(tmp_path, paid)
    ungated = ToolRegistry()

    @ungated.tool
    def pay(amount: int) -> str:
        """Pay an amount (no approval required here)."""
        paid.append(amount)
        return "paid"

    result = Agent(model=ScriptedModel(["done"]), registry=ungated).resume(ckpt)
    assert result.stop_reason == "awaiting_approval"
    assert paid == []
    assert ckpt.exists()  # still pending, nothing consumed

    result = Agent(model=ScriptedModel(["done"]), registry=ungated).resume(ckpt, {"c1": True})
    assert result.stop_reason == "final_answer"
    assert paid == [5]


def test_ungated_pending_calls_do_not_need_a_decision(tmp_path):
    paid: list[int] = []
    sent: list[str] = []
    calls = [
        {"id": "c1", "name": "pay", "arguments": {"amount": 5}},
        {"id": "c2", "name": "send", "arguments": {"text": "hi"}},
    ]
    ckpt = _paused(tmp_path, paid, calls)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid, sent))
    assert agent.resume(ckpt, {"c1": True}).stop_reason == "final_answer"
    assert paid == [5] and sent == ["hi"]


def test_a_checkpoint_without_the_gated_list_gates_every_pending_call(tmp_path):
    import json

    paid: list[int] = []
    sent: list[str] = []
    calls = [
        {"id": "c1", "name": "pay", "arguments": {"amount": 5}},
        {"id": "c2", "name": "send", "arguments": {"text": "hi"}},
    ]
    ckpt = _paused(tmp_path, paid, calls)
    data = json.loads(ckpt.read_text(encoding="utf-8"))
    assert data.pop("awaiting_approval") == ["c1"]
    ckpt.write_text(json.dumps(data), encoding="utf-8")
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(paid, sent))
    assert agent.resume(ckpt, {"c1": True}).stop_reason == "awaiting_approval"
    assert paid == [] and sent == []
