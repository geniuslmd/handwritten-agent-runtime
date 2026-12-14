"""Tool timeouts must be honest.

Python cannot kill a thread, so a tool call that exceeds its timeout
keeps running in the background. The runtime must (a) say so to the
model instead of implying the call was stopped, (b) refuse an
identical retry of a non-read-only call, which could repeat its side
effect, and (c) not keep the interpreter alive at exit because of an
abandoned call.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry


def _tool_messages(result):
    return [m for m in result.messages if m.role == "tool"]


def _appending_registry(path, delay_s: float, read_only: bool = False):
    registry = ToolRegistry()
    finished = threading.Event()

    @registry.tool(read_only=read_only)
    def append_line(text: str) -> str:
        """Append a line to the log file (slow)."""
        time.sleep(delay_s)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
        finished.set()
        return f"appended {text!r}"

    return registry, finished


def test_timeout_message_says_the_call_may_still_be_running(tmp_path):
    log = tmp_path / "log.txt"
    registry, finished = _appending_registry(log, delay_s=0.6)
    script = [
        {"tool_calls": [{"name": "append_line", "arguments": {"text": "a"}}]},
        "gave up",
    ]
    result = Agent(
        model=ScriptedModel(script), registry=registry, tool_timeout_s=0.1
    ).run("append a")
    (msg,) = _tool_messages(result)
    assert msg.is_error
    assert "timed out" in msg.content
    assert "may still be running" in msg.content
    # ... and it really was still running: the side effect lands later
    assert finished.wait(timeout=5)
    assert log.read_text(encoding="utf-8") == "a\n"


def test_identical_retry_of_timed_out_side_effecting_call_is_refused(tmp_path):
    log = tmp_path / "log.txt"
    registry, finished = _appending_registry(log, delay_s=0.5)
    call = {"name": "append_line", "arguments": {"text": "payment #1"}}
    script = [
        {"tool_calls": [call]},
        {"tool_calls": [call]},  # the model retries after the timeout
        "done",
    ]
    result = Agent(
        model=ScriptedModel(script), registry=registry, tool_timeout_s=0.1
    ).run("record the payment")
    first, retry = _tool_messages(result)
    assert first.is_error and "timed out" in first.content
    assert retry.is_error
    assert "not executed" in retry.content
    assert finished.wait(timeout=5)
    time.sleep(0.1)
    # the side effect happened exactly once, not once per attempt
    assert log.read_text(encoding="utf-8") == "payment #1\n"


def test_refusal_reports_the_late_outcome_once_known(tmp_path):
    log = tmp_path / "log.txt"
    registry, finished = _appending_registry(log, delay_s=0.3)
    call = {"name": "append_line", "arguments": {"text": "x"}}
    agent = Agent(
        model=ScriptedModel([{"tool_calls": [call]}, "first run over"]),
        registry=registry,
        tool_timeout_s=0.05,
    )
    agent.run("append x")
    assert finished.wait(timeout=5)
    time.sleep(0.05)
    agent.model = ScriptedModel([{"tool_calls": [call]}, "second run over"])
    result = agent.run("append x again")
    (msg,) = _tool_messages(result)
    assert msg.is_error and "not executed" in msg.content
    assert "finished late" in msg.content
    assert "appended 'x'" in msg.content
    assert log.read_text(encoding="utf-8") == "x\n"


def test_read_only_tools_may_be_retried_after_a_timeout(tmp_path):
    registry = ToolRegistry()
    calls = []

    @registry.tool(read_only=True)
    def lookup(key: str) -> str:
        """Slow on the first call only."""
        calls.append(key)
        if len(calls) == 1:
            time.sleep(0.4)
        return f"value of {key}"

    call = {"name": "lookup", "arguments": {"key": "k"}}
    script = [{"tool_calls": [call]}, {"tool_calls": [call]}, "done"]
    result = Agent(
        model=ScriptedModel(script), registry=registry, tool_timeout_s=0.1
    ).run("look it up")
    first, retry = _tool_messages(result)
    assert first.is_error and "timed out" in first.content
    assert not retry.is_error and retry.content == "value of k"


def test_per_tool_timeout_overrides_the_agent_default():
    registry = ToolRegistry()

    @registry.tool(timeout_s=2.0, read_only=True)
    def patient(x: str) -> str:
        """Takes a while, but has its own budget."""
        time.sleep(0.3)
        return x

    script = [{"tool_calls": [{"name": "patient", "arguments": {"x": "ok"}}]}, "done"]
    result = Agent(
        model=ScriptedModel(script), registry=registry, tool_timeout_s=0.05
    ).run("go")
    (msg,) = _tool_messages(result)
    assert not msg.is_error and msg.content == "ok"


def test_abandoned_tool_call_does_not_block_interpreter_exit():
    code = textwrap.dedent(
        """
        import time
        from handwritten_agent_runtime.models import ScriptedModel
        from handwritten_agent_runtime.runtime import Agent, ToolRegistry

        registry = ToolRegistry()

        @registry.tool
        def stuck(x: str) -> str:
            \"\"\"Never returns in time.\"\"\"
            time.sleep(30)
            return x

        script = [{"tool_calls": [{"name": "stuck", "arguments": {"x": "a"}}]}, "bye"]
        result = Agent(model=ScriptedModel(script), registry=registry,
                       tool_timeout_s=0.1).run("go")
        print(result.stop_reason)
        """
    )
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    elapsed = time.monotonic() - started
    assert proc.returncode == 0, proc.stderr
    assert "final_answer" in proc.stdout
    assert elapsed < 10, f"interpreter exit waited {elapsed:.1f}s for the tool"
