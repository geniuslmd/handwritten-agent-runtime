"""Tests for checkpointing, approval pause, and resume.

Scenario: with a checkpoint path configured and no synchronous
approval callback, a run that reaches an approval-required tool pauses
with stop_reason "awaiting_approval" and writes its full state to JSON.
A fresh Agent (or a fresh process) resumes it with explicit decisions.
A run stopped by max_steps also checkpoints and can be resumed with a
larger budget.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from handwritten_agent_runtime.models import AlwaysToolModel, ScriptedModel
from handwritten_agent_runtime.runtime import (
    Agent,
    Message,
    ToolRegistry,
    load_checkpoint,
)
from handwritten_agent_runtime.tools import build_registry

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _approval_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(approval_required=True)
    def delete_file(path: str) -> str:
        """Delete a file (sensitive; requires approval)."""
        return f"deleted {path}"

    return registry


def _paused_run(tmp_path: Path) -> Path:
    """Run once so it pauses awaiting approval; return the checkpoint."""
    ckpt = tmp_path / "run.json"
    script = [
        {"tool_calls": [{"name": "delete_file", "arguments": {"path": "/tmp/x"}}]},
    ]
    agent = Agent(
        model=ScriptedModel(script),
        registry=_approval_registry(),
        checkpoint_path=ckpt,
    )
    result = agent.run("Delete /tmp/x")
    assert result.stop_reason == "awaiting_approval"
    assert result.answer is None
    assert [c.name for c in result.pending_calls] == ["delete_file"]
    assert ckpt.exists()
    return ckpt


def _pending_id(ckpt: Path) -> str:
    (call,) = load_checkpoint(ckpt)["pending_calls"]
    return call["id"]


def test_checkpoint_file_round_trips_run_state(tmp_path):
    ckpt = tmp_path / "run.json"
    script = [
        {"tool_calls": [{"name": "delete_file", "arguments": {"path": "/tmp/x"}}]},
    ]
    agent = Agent(
        model=ScriptedModel(script),
        registry=_approval_registry(),
        checkpoint_path=ckpt,
    )
    result = agent.run("Delete /tmp/x")

    payload = load_checkpoint(ckpt)
    assert payload["version"] == 1
    assert payload["stop_reason"] == "awaiting_approval"
    assert payload["steps_used"] == result.steps == 1
    assert payload["pending_step"] == 1
    assert payload["pending_calls"][0]["name"] == "delete_file"
    assert payload["pending_calls"][0]["arguments"] == {"path": "/tmp/x"}
    # the file holds exactly the run's state — nothing more, nothing less
    assert payload["messages"] == [m.to_dict() for m in result.messages]
    assert payload["trace"] == json.loads(result.trace_json())
    # and it loads back into equal objects
    restored = [Message.from_dict(d) for d in payload["messages"]]
    assert [m.to_dict() for m in restored] == payload["messages"]


def test_resume_with_approval_granted_completes(tmp_path):
    ckpt = _paused_run(tmp_path)
    fresh = Agent(
        model=ScriptedModel(["Deleted it."]),
        registry=_approval_registry(),
    )
    result = fresh.resume(ckpt, approval_decisions={_pending_id(ckpt): True})
    assert result.stop_reason == "final_answer"
    assert result.answer == "Deleted it."
    tools = [m for m in result.messages if m.role == "tool"]
    assert len(tools) == 1
    assert tools[0].is_error is False
    assert tools[0].content == "deleted /tmp/x"
    # the resumed trace still contains the original run's spans
    assert any(e.kind == "model_call" and e.step == 1 for e in result.trace)


def test_resume_with_approval_denied_shows_model_the_denial(tmp_path):
    ckpt = _paused_run(tmp_path)
    fresh = Agent(
        model=ScriptedModel(["Understood, I will not delete it."]),
        registry=_approval_registry(),
    )
    result = fresh.resume(ckpt, approval_decisions={_pending_id(ckpt): False})
    assert result.stop_reason == "final_answer"
    tools = [m for m in result.messages if m.role == "tool"]
    assert len(tools) == 1
    assert tools[0].is_error is True
    assert "denied" in tools[0].content


def test_resume_without_decisions_pauses_again(tmp_path):
    ckpt = _paused_run(tmp_path)
    fresh = Agent(
        model=ScriptedModel(["unused"]),
        registry=_approval_registry(),
    )
    result = fresh.resume(ckpt)  # no decisions at all
    assert result.stop_reason == "awaiting_approval"
    assert [c.name for c in result.pending_calls] == ["delete_file"]
    # checkpoint was rewritten and still carries the pending call
    payload = load_checkpoint(ckpt)
    assert payload["stop_reason"] == "awaiting_approval"
    assert payload["pending_calls"][0]["name"] == "delete_file"


def test_resume_in_a_fresh_process(tmp_path):
    ckpt = _paused_run(tmp_path)
    code = (
        "import sys\n"
        "from handwritten_agent_runtime.models import ScriptedModel\n"
        "from handwritten_agent_runtime.runtime import Agent, ToolRegistry\n"
        "registry = ToolRegistry()\n"
        "@registry.tool(approval_required=True)\n"
        "def delete_file(path: str) -> str:\n"
        '    """Delete a file (sensitive; requires approval)."""\n'
        '    return f"deleted {path}"\n'
        "agent = Agent(model=ScriptedModel(['Deleted it.']), registry=registry)\n"
        f"result = agent.resume({str(ckpt)!r}, "
        f"approval_decisions={{{_pending_id(ckpt)!r}: True}})\n"
        "print(result.stop_reason)\n"
        "print(result.answer)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "final_answer" in proc.stdout
    assert "Deleted it." in proc.stdout


def test_max_steps_checkpoint_resumes_with_more_steps(tmp_path):
    ckpt = tmp_path / "run.json"
    agent = Agent(
        model=AlwaysToolModel(),
        registry=build_registry(),
        max_steps=2,
        checkpoint_path=ckpt,
    )
    result = agent.run("keep calculating forever")
    assert result.stop_reason == "max_steps"
    assert ckpt.exists()
    payload = load_checkpoint(ckpt)
    assert payload["stop_reason"] == "max_steps"
    assert payload["steps_used"] == 2
    assert payload["pending_calls"] == []

    fresh = Agent(
        model=ScriptedModel(["finally answered"]),
        registry=build_registry(),
    )
    resumed = fresh.resume(ckpt, extra_steps=3)
    assert resumed.stop_reason == "final_answer"
    assert resumed.answer == "finally answered"
    # step numbering continues from the checkpoint, it does not restart
    assert resumed.steps == 3
    # the pre-checkpoint conversation is still there
    assert len(resumed.messages) > len(result.messages)
