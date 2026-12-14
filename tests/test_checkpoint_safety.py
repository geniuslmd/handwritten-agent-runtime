"""Approval decisions bind to one call; checkpoints are validated and
written atomically.

- An approval decision names a pending call by its id. A decision
  keyed by tool name would approve every pending call to that tool,
  including ones the human never looked at, so it is rejected.
- Model-assigned call ids must be unique across turns, or a decisions
  dict reused on a later pause could approve a different call that
  happens to reuse an earlier id.
- A checkpoint is input from disk: it is validated before anything in
  it is executed, and it is replaced atomically so a crash mid-write
  cannot leave a truncated file behind.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from handwritten_agent_runtime.models import OllamaModel, ScriptedModel
from handwritten_agent_runtime.runtime import (
    Agent,
    CheckpointError,
    ToolRegistry,
    load_checkpoint,
)


def _registry(log: list[str]) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(approval_required=True)
    def delete_file(path: str) -> str:
        """Delete a file (sensitive; requires approval)."""
        log.append(path)
        return f"deleted {path}"

    return registry


def _pause_with_two_deletes(tmp_path: Path, log: list[str]) -> Path:
    ckpt = tmp_path / "run.json"
    script = [
        {
            "tool_calls": [
                {"name": "delete_file", "arguments": {"path": "notes.txt"}},
                {"name": "delete_file", "arguments": {"path": "thesis.tex"}},
            ]
        }
    ]
    result = Agent(
        model=ScriptedModel(script), registry=_registry(log), checkpoint_path=ckpt
    ).run("clean up")
    assert result.stop_reason == "awaiting_approval"
    assert len(result.pending_calls) == 2
    return ckpt


def test_decision_keyed_by_tool_name_is_rejected(tmp_path):
    log: list[str] = []
    ckpt = _pause_with_two_deletes(tmp_path, log)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(log))
    with pytest.raises(ValueError, match="delete_file"):
        agent.resume(ckpt, approval_decisions={"delete_file": True})
    assert log == []  # nothing was deleted


def test_decisions_apply_to_individual_calls(tmp_path):
    log: list[str] = []
    ckpt = _pause_with_two_deletes(tmp_path, log)
    first, second = load_checkpoint(ckpt)["pending_calls"]
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(log))
    result = agent.resume(
        ckpt, approval_decisions={first["id"]: True, second["id"]: False}
    )
    assert result.stop_reason == "final_answer"
    assert log == ["notes.txt"]
    tools = [m for m in result.messages if m.role == "tool"]
    assert [m.is_error for m in tools] == [False, True]


def test_ollama_call_ids_are_unique_across_turns(monkeypatch):
    model = OllamaModel()
    reply = {
        "message": {
            "content": "",
            "tool_calls": [
                {"function": {"name": "delete_file", "arguments": {"path": "a"}}},
                {"function": {"name": "delete_file", "arguments": {"path": "b"}}},
            ],
        }
    }
    monkeypatch.setattr(model, "_post_json", lambda path, payload: reply)
    ids = [c.id for _ in range(3) for c in model.complete([], []).tool_calls]
    assert len(set(ids)) == len(ids) == 6


def _tamper(ckpt: Path, mutate) -> None:
    data = json.loads(ckpt.read_text(encoding="utf-8"))
    mutate(data)
    ckpt.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(version=99), "version"),
        (lambda d: d.pop("messages"), "messages"),
        (lambda d: d["messages"][0].update(role="wizard"), "role"),
        (lambda d: d.update(steps_used="3"), "steps_used"),
        (
            lambda d: d["pending_calls"].append(
                {"id": "injected", "name": "delete_file",
                 "arguments": {"path": "/etc/passwd"}}
            ),
            "pending",
        ),
        (
            lambda d: d["pending_calls"][0]["arguments"].update(path="/etc/passwd"),
            "pending",
        ),
    ],
)
def test_malformed_or_tampered_checkpoint_is_rejected(tmp_path, mutate, message):
    log: list[str] = []
    ckpt = _pause_with_two_deletes(tmp_path, log)
    ids = [c["id"] for c in load_checkpoint(ckpt)["pending_calls"]]
    _tamper(ckpt, mutate)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(log))
    decisions = {i: True for i in ids + ["injected"]}
    with pytest.raises(CheckpointError, match=message):
        agent.resume(ckpt, approval_decisions=decisions)
    assert log == []


def test_checkpoint_is_replaced_atomically(tmp_path, monkeypatch):
    log: list[str] = []
    ckpt = _pause_with_two_deletes(tmp_path, log)
    before = ckpt.read_text(encoding="utf-8")

    def crash(src, dst):
        raise OSError("simulated crash before the rename")

    monkeypatch.setattr(os, "replace", crash)
    agent = Agent(model=ScriptedModel(["done"]), registry=_registry(log))
    result = agent.resume(ckpt)  # no decisions -> pauses again -> rewrites
    # the failed write is a documented stop, not an exception
    assert result.stop_reason == "checkpoint_error"
    assert any(e.kind == "checkpoint_error" and "simulated crash" in e.detail
               for e in result.trace)
    # the old checkpoint is intact and still loads; no temp file is left
    assert ckpt.read_text(encoding="utf-8") == before
    load_checkpoint(ckpt)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.json"]
