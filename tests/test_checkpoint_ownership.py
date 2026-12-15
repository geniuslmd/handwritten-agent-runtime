"""In-progress checkpoints belong to a running run; checkpoint writes
that fail stop the run cleanly; consumed copies are never overwritten."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from handwritten_agent_runtime import runtime
from handwritten_agent_runtime.checkpoint import consumed_copies
from handwritten_agent_runtime.messages import ModelResponse, ToolCall
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, CheckpointError, ToolRegistry


def _registry(sent: list[str]) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool
    def send(to: str) -> str:
        """Send a message (not read-only, no approval)."""
        sent.append(to)
        return "sent"

    @registry.tool(approval_required=True)
    def pay(amount: int) -> str:
        """Pay (requires approval)."""
        sent.append(f"pay {amount}")
        return "paid"

    return registry


def _send(to: str, call_id: str) -> dict:
    return {"tool_calls": [{"id": call_id, "name": "send", "arguments": {"to": to}}]}


# 1. an in-progress checkpoint is not resumed while its run is alive -----


def test_in_progress_checkpoint_of_a_live_run_is_refused(tmp_path):
    ckpt = tmp_path / "cp.json"
    sent: list[str] = []
    gate = threading.Event()

    class SlowSecondCall:
        calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return ModelResponse(tool_calls=[ToolCall("1", "send", {"to": "a"})])
            gate.wait(5)
            return ModelResponse(content="done")

    out: dict[str, str] = {}

    def run_owner() -> None:
        agent = Agent(SlowSecondCall(), _registry(sent), checkpoint_path=ckpt)
        out["stop"] = agent.run("x").stop_reason

    owner = threading.Thread(target=run_owner)
    owner.start()
    for _ in range(100):  # wait for the in-progress checkpoint
        if ckpt.exists():
            break
        time.sleep(0.02)
    try:
        intruder = Agent(ScriptedModel([_send("b", "2"), "done"]), _registry(sent))
        with pytest.raises(CheckpointError, match="still running"):
            intruder.resume(ckpt)
        assert ckpt.exists()  # nothing was claimed
    finally:
        gate.set()
        owner.join()
    assert out["stop"] == "final_answer"
    assert sent == ["a"]  # the intruder sent nothing
    assert not ckpt.exists()  # the owner removed its own checkpoint


def _in_progress_checkpoint(tmp_path: Path, sent: list[str]) -> Path:
    ckpt = tmp_path / "cp.json"

    class DownAfterTools:
        calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return ModelResponse(tool_calls=[ToolCall("1", "send", {"to": "a"})])
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Agent(DownAfterTools(), _registry(sent), checkpoint_path=ckpt).run("x")
    assert json.loads(ckpt.read_text(encoding="utf-8"))["stop_reason"] == "in_progress"
    return ckpt


def test_in_progress_checkpoint_of_a_finished_run_resumes(tmp_path):
    sent: list[str] = []
    ckpt = _in_progress_checkpoint(tmp_path, sent)  # its run was interrupted
    result = Agent(ScriptedModel(["done"]), _registry(sent)).resume(ckpt)
    assert result.stop_reason == "final_answer"
    assert sent == ["a"]


def _set_owner(ckpt: Path, **owner) -> None:
    data = json.loads(ckpt.read_text(encoding="utf-8"))
    data["owner"].update(owner)
    ckpt.write_text(json.dumps(data), encoding="utf-8")


def test_an_owner_that_cannot_be_checked_needs_force(tmp_path):
    sent: list[str] = []
    ckpt = _in_progress_checkpoint(tmp_path, sent)
    _set_owner(ckpt, host="another-machine")
    agent = Agent(ScriptedModel(["done"]), _registry(sent))
    with pytest.raises(CheckpointError, match="cannot be checked"):
        agent.resume(ckpt)
    assert agent.resume(ckpt, force=True).stop_reason == "final_answer"
    assert sent == ["a"]


@pytest.mark.skipif(sys.platform == "win32", reason="pid probing is off on Windows")
def test_an_owner_process_that_exited_does_not_block_resume(tmp_path):
    sent: list[str] = []
    ckpt = _in_progress_checkpoint(tmp_path, sent)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    _set_owner(ckpt, pid=child.pid)
    result = Agent(ScriptedModel(["done"]), _registry(sent)).resume(ckpt)
    assert result.stop_reason == "final_answer"


# 2. checkpoint paths are checked early; failed writes stop the run --------


def test_an_unwritable_checkpoint_path_is_refused_at_construction(tmp_path):
    blocked = tmp_path / "file-not-dir"
    blocked.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not writable"):
        Agent(ScriptedModel(["hi"]), _registry([]), checkpoint_path=blocked / "cp.json")


def test_a_file_that_is_not_a_checkpoint_is_never_overwritten(tmp_path):
    notes = tmp_path / "notes.json"
    notes.write_text('{"precious": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a checkpoint"):
        Agent(ScriptedModel(["hi"]), _registry([]), checkpoint_path=notes)
    assert notes.read_text(encoding="utf-8") == '{"precious": true}'


def test_a_failed_checkpoint_write_is_a_stop_not_an_exception(tmp_path, monkeypatch):
    sent: list[str] = []

    def disk_full(path, payload):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(runtime, "write_checkpoint_file", disk_full)
    agent = Agent(
        ScriptedModel([_send("a", "1"), _send("b", "2"), "done"]),
        _registry(sent),
        checkpoint_path=tmp_path / "cp.json",
    )
    result = agent.run("x")
    assert result.stop_reason == "checkpoint_error"
    assert sent == ["a"]  # stopped before running tools a resume could not know about
    errors = [e for e in result.trace if e.kind == "checkpoint_error"]
    assert errors and "No space left" in errors[0].detail


def test_a_failed_pause_checkpoint_is_reported(tmp_path, monkeypatch):
    def disk_full(path, payload):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(runtime, "write_checkpoint_file", disk_full)
    agent = Agent(
        ScriptedModel([{"tool_calls": [{"id": "p", "name": "pay", "arguments": {"amount": 5}}]}]),
        _registry([]),
        checkpoint_path=tmp_path / "cp.json",
    )
    result = agent.run("pay")
    assert result.stop_reason == "checkpoint_error"
    assert [c.id for c in result.pending_calls] == ["p"]


# 4. consumed copies are kept, never overwritten ---------------------------


def test_each_resume_keeps_its_own_consumed_copy(tmp_path):
    sent: list[str] = []
    ckpt = tmp_path / "cp.json"
    pay = {"tool_calls": [{"id": "p1", "name": "pay", "arguments": {"amount": 1}}]}
    Agent(ScriptedModel([pay]), _registry(sent), checkpoint_path=ckpt).run("pay")
    pay2 = {"tool_calls": [{"id": "p2", "name": "pay", "arguments": {"amount": 2}}]}
    # first resume pays 1, then pauses again on a second payment
    first = Agent(ScriptedModel([pay2]), _registry(sent)).resume(ckpt, {"p1": True})
    assert first.stop_reason == "awaiting_approval"
    second = Agent(ScriptedModel(["done"]), _registry(sent)).resume(ckpt, {"p2": True})
    assert second.stop_reason == "final_answer"
    copies = consumed_copies(ckpt)
    assert len(copies) == 2 and len({c.name for c in copies}) == 2
    states = [json.loads(c.read_text(encoding="utf-8"))["pending_calls"][0]["id"] for c in copies]
    assert sorted(states) == ["p1", "p2"]
    with pytest.raises(CheckpointError, match="already resumed"):
        Agent(ScriptedModel(["done"]), _registry(sent)).resume(ckpt, {"p2": True})
    assert sent == ["pay 1", "pay 2"]


# 5. resume() uses its path without changing the Agent -----------------------


def _paused(tmp_path, sent: list[str]) -> Path:
    ckpt = tmp_path / "cp.json"
    pay = {"tool_calls": [{"id": "p1", "name": "pay", "arguments": {"amount": 5}}]}
    first = Agent(ScriptedModel([pay]), _registry(sent), checkpoint_path=ckpt).run("pay")
    assert first.stop_reason == "awaiting_approval"
    return ckpt


def test_resume_does_not_change_the_agents_checkpoint_path(tmp_path):
    sent: list[str] = []
    ckpt = _paused(tmp_path, sent)
    pay2 = {"tool_calls": [{"id": "p2", "name": "pay", "arguments": {"amount": 7}}]}
    agent = Agent(ScriptedModel(["paid", pay2]), _registry(sent))
    assert agent.resume(ckpt, {"p1": True}).stop_reason == "final_answer"
    assert agent.checkpoint_path is None
    # a later run of this agent has no checkpoint: the gated call is
    # denied, not paused into the resumed run's file
    later = agent.run("pay again")
    assert later.stop_reason != "awaiting_approval"
    assert not ckpt.exists()
    assert sent == ["pay 5"]

    own = tmp_path / "own.json"
    other = Agent(ScriptedModel([pay2]), _registry(sent), checkpoint_path=own)
    (tmp_path / "b").mkdir()
    ckpt2 = _paused(tmp_path / "b", sent)
    assert other.resume(ckpt2, {"p1": True}).stop_reason == "awaiting_approval"
    assert other.checkpoint_path == str(own)
    assert not own.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions and a non-root user",
)
def test_resume_validates_its_checkpoint_path(tmp_path):
    sent: list[str] = []
    ckpt = _paused(tmp_path, sent)
    tmp_path.chmod(0o500)  # the checkpoint can be read, not claimed or rewritten
    try:
        with pytest.raises(ValueError, match="not writable"):
            Agent(ScriptedModel(["paid"]), _registry(sent)).resume(ckpt, {"p1": True})
    finally:
        tmp_path.chmod(0o700)
    assert sent == []
    assert ckpt.exists()


# 6. a failed post-turn checkpoint sets the stale one aside -----------------


def _charging_registry(charged: list[int]) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool
    def charge(amount: int) -> str:
        """Charge a card (not read-only, not idempotent)."""
        charged.append(amount)
        return "charged"

    return registry


def _charge(amount: int, call_id: str) -> dict:
    return {"tool_calls": [{"id": call_id, "name": "charge", "arguments": {"amount": amount}}]}


def _fail_after(monkeypatch, good_writes: int) -> None:
    real = runtime.write_checkpoint_file
    count = {"n": 0}

    def flaky(path, payload):
        count["n"] += 1
        if count["n"] > good_writes:
            raise OSError(28, "No space left on device")
        real(path, payload)

    monkeypatch.setattr(runtime, "write_checkpoint_file", flaky)


def test_a_stale_checkpoint_cannot_rerun_a_completed_turn(tmp_path, monkeypatch):
    ckpt = tmp_path / "cp.json"
    charged: list[int] = []
    _fail_after(monkeypatch, good_writes=1)  # step 1 recorded, step 2 not
    script = [_charge(1, "c1"), _charge(2, "c2"), "done"]
    agent = Agent(ScriptedModel(script), _charging_registry(charged), checkpoint_path=ckpt)
    result = agent.run("charge 1, then 2")
    assert result.stop_reason == "checkpoint_error"
    assert charged == [1, 2]
    # the step-1 checkpoint does not know charge(2) ran; its run is over,
    # so the owner check would no longer stop a resume from running it again
    assert not ckpt.exists()
    assert result.stale_checkpoint is not None
    stale = Path(result.stale_checkpoint)
    assert stale.name.startswith("cp.json.stale-")
    assert json.loads(stale.read_text(encoding="utf-8"))["steps_used"] == 1
    assert any("set aside" in e.detail for e in result.trace if e.kind == "checkpoint_error")
    monkeypatch.undo()
    later = Agent(ScriptedModel([_charge(2, "c2"), "done"]), _charging_registry(charged))
    with pytest.raises(CheckpointError, match="set aside"):
        later.resume(ckpt)
    assert charged == [1, 2]


def test_a_stale_checkpoint_that_cannot_be_moved_is_reported(tmp_path, monkeypatch):
    ckpt = tmp_path / "cp.json"
    _fail_after(monkeypatch, good_writes=1)

    real_replace = os.replace

    def no_set_aside(src, dst):
        if ".stale-" in str(dst):
            raise PermissionError(13, "Permission denied")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", no_set_aside)
    script = [_charge(1, "c1"), _charge(2, "c2"), "done"]
    result = Agent(
        ScriptedModel(script), _charging_registry([]), checkpoint_path=ckpt
    ).run("x")
    assert result.stop_reason == "checkpoint_error"
    assert result.stale_checkpoint == str(ckpt)
    assert any("do not resume" in e.detail for e in result.trace)


def test_a_failed_stop_checkpoint_leaves_the_last_consistent_one(tmp_path, monkeypatch):
    """A model_error checkpoint that cannot be written is not a stale
    turn: no call ran after the step-1 checkpoint, which stays usable."""
    ckpt = tmp_path / "cp.json"
    charged: list[int] = []
    _fail_after(monkeypatch, good_writes=1)

    class DownAfterOneTurn:
        calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return ModelResponse(tool_calls=[ToolCall("c1", "charge", {"amount": 1})])
            raise ValueError("model down")

    result = Agent(
        DownAfterOneTurn(), _charging_registry(charged), checkpoint_path=ckpt
    ).run("x")
    assert result.stop_reason == "checkpoint_error"
    assert result.stale_checkpoint is None
    assert json.loads(ckpt.read_text(encoding="utf-8"))["steps_used"] == 1
    monkeypatch.undo()
    resumed = Agent(ScriptedModel(["done"]), _charging_registry(charged)).resume(ckpt)
    assert resumed.stop_reason == "final_answer"
    assert charged == [1]


# 7. a fresh run never overwrites another run's checkpoint -----------------


def test_a_fresh_run_refuses_a_path_holding_a_paused_checkpoint(tmp_path):
    sent: list[str] = []
    ckpt = _paused(tmp_path, sent)
    before = ckpt.read_bytes()
    other = Agent(ScriptedModel(["hi"]), _registry(sent), checkpoint_path=ckpt)
    with pytest.raises(CheckpointError, match="another run"):
        other.run("unrelated")
    with pytest.raises(CheckpointError, match="another run"):
        other.run_events("unrelated")  # refused before the first event
    assert ckpt.read_bytes() == before
    # the paused run is intact and still resumes
    done = Agent(ScriptedModel(["paid"]), _registry(sent)).resume(ckpt, {"p1": True})
    assert done.stop_reason == "final_answer"
    assert sent == ["pay 5"]


def test_the_same_agent_cannot_start_over_its_own_paused_run(tmp_path):
    sent: list[str] = []
    ckpt = tmp_path / "cp.json"
    pay = {"tool_calls": [{"id": "p1", "name": "pay", "arguments": {"amount": 5}}]}
    agent = Agent(ScriptedModel([pay, "hi"]), _registry(sent), checkpoint_path=ckpt)
    assert agent.run("pay").stop_reason == "awaiting_approval"
    with pytest.raises(CheckpointError, match="another run"):
        agent.run("something else")
    assert json.loads(ckpt.read_text(encoding="utf-8"))["pending_calls"][0]["id"] == "p1"


def test_overwrite_checkpoint_allows_replacing_it(tmp_path):
    sent: list[str] = []
    ckpt = _paused(tmp_path, sent)
    agent = Agent(
        ScriptedModel(["hi"]), _registry(sent), checkpoint_path=ckpt,
        overwrite_checkpoint=True,
    )
    assert agent.run("unrelated").stop_reason == "final_answer"


def test_a_checkpoint_that_appears_mid_run_is_not_overwritten(tmp_path):
    sent: list[str] = []
    (tmp_path / "a").mkdir()
    paused = _paused(tmp_path / "a", sent)
    ckpt = tmp_path / "cp.json"
    foreign = paused.read_bytes()

    class Racer:
        calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                ckpt.write_bytes(foreign)  # another run's checkpoint lands here
                return ModelResponse(tool_calls=[ToolCall("1", "send", {"to": "a"})])
            return ModelResponse(content="done")

    result = Agent(Racer(), _registry(sent), checkpoint_path=ckpt).run("x")
    assert result.stop_reason == "checkpoint_error"
    assert ckpt.read_bytes() == foreign
    assert result.stale_checkpoint is None  # not this run's file
    assert any("another run" in e.detail for e in result.trace)
