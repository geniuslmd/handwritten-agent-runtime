"""Writes are serialized by default; reads still run concurrently."""

from __future__ import annotations

import threading
import time

import pytest

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry


def _registry(log: list[tuple[str, str]]) -> ToolRegistry:
    registry = ToolRegistry()
    lock = threading.Lock()

    def record(event: str, name: str) -> None:
        with lock:
            log.append((event, name))

    @registry.tool
    def write(name: str) -> str:
        """A side-effecting call."""
        record("start", name)
        time.sleep(0.15)
        record("end", name)
        return name

    @registry.tool(read_only=True)
    def read(name: str) -> str:
        """A read-only call."""
        record("start", name)
        time.sleep(0.15)
        record("end", name)
        return name

    return registry


def _turn(*calls: tuple[str, str]):
    return [
        {"tool_calls": [{"name": tool, "arguments": {"name": n}} for tool, n in calls]},
        "done",
    ]


def _overlapping(log: list[tuple[str, str]]) -> set[str]:
    """Names that were running while another call was running."""
    running: set[str] = set()
    overlapped: set[str] = set()
    for event, name in log:
        if event == "start":
            if running:
                overlapped |= running | {name}
            running.add(name)
        else:
            running.discard(name)
    return overlapped


def test_writes_never_overlap_by_default():
    log: list[tuple[str, str]] = []
    agent = Agent(
        model=ScriptedModel(_turn(("write", "w1"), ("write", "w2"))), registry=_registry(log)
    )
    result = agent.run("go")
    assert _overlapping(log) == set()
    assert [m.content for m in result.messages if m.role == "tool"] == ["w1", "w2"]


def test_reads_still_run_concurrently_and_a_write_runs_alone():
    log: list[tuple[str, str]] = []
    script = _turn(("read", "r1"), ("read", "r2"), ("write", "w"), ("read", "r3"))
    result = Agent(model=ScriptedModel(script), registry=_registry(log)).run("go")
    assert _overlapping(log) == {"r1", "r2"}
    # request order is kept: w starts after r1/r2 end, r3 after w ends
    assert log.index(("start", "w")) > log.index(("end", "r2"))
    assert log.index(("start", "r3")) > log.index(("end", "w"))
    assert [m.content for m in result.messages if m.role == "tool"] == ["r1", "r2", "w", "r3"]


def test_all_mode_restores_full_concurrency():
    log: list[tuple[str, str]] = []
    agent = Agent(
        model=ScriptedModel(_turn(("write", "w1"), ("write", "w2"))),
        registry=_registry(log),
        tool_concurrency="all",
    )
    agent.run("go")
    assert _overlapping(log) == {"w1", "w2"}


def test_none_mode_runs_reads_one_at_a_time():
    log: list[tuple[str, str]] = []
    agent = Agent(
        model=ScriptedModel(_turn(("read", "r1"), ("read", "r2"))),
        registry=_registry(log),
        tool_concurrency="none",
    )
    agent.run("go")
    assert _overlapping(log) == set()


def test_unknown_concurrency_mode_is_rejected():
    with pytest.raises(ValueError):
        Agent(model=ScriptedModel([]), registry=ToolRegistry(), tool_concurrency="some")
