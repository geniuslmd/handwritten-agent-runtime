"""Tests for trajectory record & replay (handwritten_agent_runtime/models.py).

A run recorded with RecordingModel can be played back with
ReplayModel: the tool executions really happen again (they are
deterministic), the model is served from the cassette, and in strict
mode every request must match the recording exactly — so a live
run, once recorded, becomes an offline regression test.

The last test replays a cassette recorded from a *real* Ollama run
(eval/cassettes/ollama-calc-1.json, see eval/record_cassette.py);
it needs no Ollama server at test time.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handwritten_agent_runtime.models import (
    RecordingModel,
    ReplayMismatchError,
    ReplayModel,
    ScriptedModel,
)
from handwritten_agent_runtime.runtime import Agent, Message
from handwritten_agent_runtime.tools import build_registry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTION = "What is 123 * 45 + 6? Use the calculator tool."
SCRIPT = [
    {"tool_calls": [{"name": "calculator",
                     "arguments": {"expression": "123 * 45 + 6"}}]},
    "The answer is 5541.",
]


def _record_scripted_run() -> RecordingModel:
    recorder = RecordingModel(ScriptedModel(SCRIPT))
    agent = Agent(model=recorder, registry=build_registry(), max_steps=6)
    result = agent.run(QUESTION)
    assert result.stop_reason == "final_answer"
    return recorder


def test_record_and_replay_reproduces_the_run(tmp_path):
    recorder = _record_scripted_run()
    assert len(recorder.records) == 2
    cassette_path = tmp_path / "cassette.json"
    recorder.save(cassette_path)
    assert json.loads(cassette_path.read_text(encoding="utf-8"))["version"] == 1

    replay = ReplayModel(cassette_path)  # strict by default
    agent = Agent(model=replay, registry=build_registry(), max_steps=6)
    result = agent.run(QUESTION)
    assert result.stop_reason == "final_answer"
    assert result.answer == "The answer is 5541."
    replay.assert_finished()


def test_replay_strict_mode_detects_a_different_request():
    recorder = _record_scripted_run()
    replay = ReplayModel(recorder.cassette())
    with pytest.raises(ReplayMismatchError, match="mismatch"):
        replay.complete(
            [Message(role="user", content="a different question")],
            [],
        )


def test_replay_strict_mode_detects_tool_spec_drift():
    recorder = _record_scripted_run()
    replay = ReplayModel(recorder.cassette())
    messages = [Message(role="user", content=QUESTION)]
    with pytest.raises(ReplayMismatchError, match="tool specs"):
        replay.complete(messages, [{"name": "other", "description": "x",
                                    "parameters": {}}])


def test_replay_lenient_mode_serves_responses_in_order():
    recorder = _record_scripted_run()
    replay = ReplayModel(recorder.cassette(), strict=False)
    response = replay.complete(
        [Message(role="user", content="anything at all")], []
    )
    assert [c.name for c in response.tool_calls] == ["calculator"]
    response = replay.complete([Message(role="user", content="?")], [])
    assert response.content == "The answer is 5541."
    with pytest.raises(ReplayMismatchError, match="exhausted"):
        replay.complete([Message(role="user", content="?")], [])


def test_replay_of_live_ollama_cassette_offline():
    cassette_path = (
        PROJECT_ROOT / "eval" / "cassettes" / "ollama-calc-1.json"
    )
    assert cassette_path.exists(), (
        "live cassette missing; record it with "
        ".venv/bin/python eval/record_cassette.py"
    )
    replay = ReplayModel(cassette_path)
    agent = Agent(
        model=replay,
        registry=build_registry(),
        max_steps=6,
        tool_timeout_s=30,
    )
    result = agent.run(QUESTION)
    assert result.stop_reason == "final_answer"
    assert result.answer is not None and "5541" in result.answer
    replay.assert_finished()
