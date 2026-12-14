"""Tests for the execution patterns in handwritten_agent_runtime/patterns.py:

plan-and-execute (happy path, one replan, unrecovered failure),
evaluator-optimizer (pass, fail-then-pass, exhaustion, malformed
evaluator output), and sub-agent delegation (summary-only return,
tool-subset enforcement, child failure surfacing).
"""

from __future__ import annotations

import time

from handwritten_agent_runtime.models import AlwaysToolModel, ScriptedModel
from handwritten_agent_runtime.patterns import EvaluatorOptimizer, PlanExecutor, make_delegate_tool
from handwritten_agent_runtime.runtime import Agent
from handwritten_agent_runtime.tools import build_registry


def tool_messages(result):
    return [m for m in result.messages if m.role == "tool"]


# plan-and-execute --------------------------------------------------------------


def test_plan_execute_happy_path():
    script = [
        '["add the numbers", "shout the word"]',
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "2 + 3"}}]},
        "the sum is 5",
        "shouting done: HI",
        "Final: the sum is 5 and the word was shouted.",
    ]
    executor = PlanExecutor(model=ScriptedModel(script), registry=build_registry())
    result = executor.run("add 2+3, then shout hi")
    assert result.stop_reason == "final_answer"
    assert result.replans == 0
    assert result.plan == ["add the numbers", "shout the word"]
    assert [s.status for s in result.steps] == ["ok", "ok"]
    assert result.steps[0].result == "the sum is 5"
    assert result.answer == "Final: the sum is 5 and the word was shouted."
    kinds = [e.kind for e in result.trace]
    assert "plan" in kinds
    assert kinds.count("plan_step") == 2
    assert "synthesis" in kinds


def test_plan_execute_step_failure_triggers_exactly_one_replan():
    script = [
        '["first part", "second part"]',
        "first done",
        # step "second part" burns its whole step budget on tool calls
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        '["second part, simpler"]',
        "second done",
        "all done",
    ]
    executor = PlanExecutor(
        model=ScriptedModel(script), registry=build_registry(), step_max_steps=2
    )
    result = executor.run("a two-part task")
    assert result.replans == 1
    assert result.stop_reason == "final_answer"
    assert [s.status for s in result.steps] == ["ok", "failed", "ok"]
    assert result.steps[1].stop_reason == "max_steps"
    assert result.answer == "all done"
    replans = [e for e in result.trace if e.kind == "replan"]
    assert len(replans) == 1
    assert replans[0].data["steps"] == ["second part, simpler"]


def test_plan_execute_unrecovered_failure_is_reported():
    script = [
        '["first part", "second part"]',
        "first done",
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        '["second part, retry"]',
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
        "partial answer",
    ]
    executor = PlanExecutor(
        model=ScriptedModel(script), registry=build_registry(), step_max_steps=2
    )
    result = executor.run("a two-part task")
    assert result.replans == 1  # still only one replan, even though it failed too
    assert result.stop_reason == "step_failed"
    assert [s.status for s in result.steps] == ["ok", "failed", "failed"]
    assert result.answer == "partial answer"  # synthesis over what exists


def test_plan_execute_steps_run_in_fresh_contexts():
    model = ScriptedModel(
        [
            '["step one", "step two"]',
            "one done",
            "two done",
            "synthesis",
        ]
    )
    executor = PlanExecutor(model=model, registry=build_registry())
    executor.run("task")
    # calls: plan, step1, step2, synthesis. The step-2 call must NOT
    # contain step 1's conversation — only the task, accumulated results
    # and its own step (isolation), i.e. a short fresh message list.
    step2_call = model.calls[2]
    assert len(step2_call) == 1
    assert step2_call[0].role == "user"
    assert "step two" in step2_call[0].content
    assert "one done" in step2_call[0].content  # prior results are passed as text


# evaluator-optimizer -------------------------------------------------------------


def test_evaluator_passes_on_first_try():
    model = ScriptedModel(["draft one", '{"score": 0.9, "feedback": "great"}'])
    result = EvaluatorOptimizer(model=model, threshold=0.8).run("write something")
    assert result.stop_reason == "accepted"
    assert result.iterations == 1
    assert result.score == 0.9
    assert result.answer == "draft one"


def test_evaluator_fail_then_pass_uses_feedback():
    model = ScriptedModel(
        [
            "short draft",
            '{"score": 0.3, "feedback": "too short"}',
            "a much longer and better draft",
            '{"score": 0.85, "feedback": "good now"}',
        ]
    )
    result = EvaluatorOptimizer(model=model, threshold=0.8).run("write an essay")
    assert result.stop_reason == "accepted"
    assert result.iterations == 2
    assert result.answer == "a much longer and better draft"
    # the regeneration prompt carried the evaluator's feedback verbatim
    prompts = [call[-1].content for call in model.calls]
    assert any("too short" in p for p in prompts)


def test_evaluator_exhaustion_returns_best_so_far():
    model = ScriptedModel(
        [
            "version one",
            '{"score": 0.5, "feedback": "meh"}',
            "version two",
            '{"score": 0.4, "feedback": "worse"}',
        ]
    )
    result = EvaluatorOptimizer(model=model, threshold=0.8, max_iterations=2).run(
        "task"
    )
    assert result.stop_reason == "max_iterations"
    assert result.answer == "version one"  # best-so-far, not the last one
    assert result.score == 0.5
    assert len(result.evaluations) == 2


def test_evaluator_malformed_output_is_handled_not_a_crash():
    model = ScriptedModel(
        [
            "version one",
            "I think it is pretty good, honestly. No JSON here.",
            "version two",
            '{"score": 0.95, "feedback": "fine"}',
        ]
    )
    result = EvaluatorOptimizer(model=model, threshold=0.8).run("task")
    assert result.stop_reason == "accepted"
    assert result.answer == "version two"
    assert result.evaluations[0].parse_ok is False
    assert result.evaluations[0].score == 0.0
    assert "not valid JSON" in result.evaluations[0].feedback


# sub-agent delegation --------------------------------------------------------------


def _registry_with_delegate(child_model, allowed, recorder, **kwargs):
    registry = build_registry()
    registry.register_tool(
        make_delegate_tool(
            model=child_model,
            registry=registry,
            allowed_tools=allowed,
            recorder=recorder,
            **kwargs,
        )
    )
    return registry


def test_delegation_returns_summary_only():
    recorder: list = []
    child_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "calculator", "arguments": {"expression": "123 + 456"}}]},
            "research complete",
        ]
    )
    registry = _registry_with_delegate(child_model, ["calculator"], recorder)
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "compute 123 + 456"}}]},
            "parent final",
        ]
    )
    result = Agent(
        model=parent_model, registry=registry, tool_timeout_s=30
    ).run("delegate the math")
    assert result.stop_reason == "final_answer"
    tools = tool_messages(result)
    assert len(tools) == 1
    assert tools[0].content == "research complete"
    # the child's intermediate tool result (579) never enters the parent
    assert all("579" not in m.content for m in result.messages)
    # the parent's trace records one delegation span with the child step count
    spans = [
        e
        for e in result.trace
        if e.kind == "tool_result" and e.name == "delegate_task"
    ]
    assert len(spans) == 1
    assert spans[0].data["delegated"] is True
    assert spans[0].data["child_steps"] == 2
    assert len(recorder) == 1


def test_delegation_tool_subset_is_enforced():
    recorder: list = []
    child_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
            "could not use the calculator",
        ]
    )
    # the child may convert units, but the calculator is NOT in its subset
    registry = _registry_with_delegate(child_model, ["unit_convert"], recorder)
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "add numbers"}}]},
            "parent final",
        ]
    )
    result = Agent(
        model=parent_model, registry=registry, tool_timeout_s=30
    ).run("delegate")
    assert result.stop_reason == "final_answer"
    assert len(recorder) == 1
    child_tools = tool_messages(recorder[0])
    assert len(child_tools) == 1
    assert child_tools[0].is_error is True
    assert "unknown tool" in child_tools[0].content


def test_delegation_child_failure_surfaces_as_tool_error():
    recorder: list = []
    registry = _registry_with_delegate(
        AlwaysToolModel(), ["calculator"], recorder, max_steps=2
    )
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "loop forever"}}]},
            "the subtask failed, answering anyway",
        ]
    )
    result = Agent(
        model=parent_model, registry=registry, tool_timeout_s=30
    ).run("delegate")
    assert result.stop_reason == "final_answer"
    assert result.answer == "the subtask failed, answering anyway"
    tools = tool_messages(result)
    assert len(tools) == 1
    assert tools[0].is_error is True
    assert "did not complete" in tools[0].content
    assert recorder[0].stop_reason == "max_steps"


class _SlowModel:
    """Wraps a model and sleeps before every completion."""

    def __init__(self, inner, delay_s: float) -> None:
        self.inner = inner
        self.delay_s = delay_s
        self.calls = 0

    def complete(self, messages, tool_specs):
        self.calls += 1
        time.sleep(self.delay_s)
        return self.inner.complete(messages, tool_specs)


def test_delegation_is_not_bound_by_the_parents_tool_timeout():
    """A child run is several model calls long; it must not inherit the
    parent's per-tool timeout (meant for single tool calls)."""
    recorder: list = []
    child_model = _SlowModel(
        ScriptedModel(
            [
                {"tool_calls": [{"name": "calculator",
                                 "arguments": {"expression": "2+2"}}]},
                "child says 4",
            ]
        ),
        delay_s=0.3,
    )
    registry = build_registry()
    registry.register_tool(
        make_delegate_tool(
            model=child_model,
            registry=build_registry(),
            allowed_tools=["calculator"],
            recorder=recorder,
        )
    )
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "2+2"}}]},
            "parent final",
        ]
    )
    # the parent's default tool timeout is far shorter than the child run
    result = Agent(
        model=parent_model, registry=registry, tool_timeout_s=0.2
    ).run("delegate")
    tools = tool_messages(result)
    assert tools[0].is_error is False, tools[0].content
    assert tools[0].content == "child says 4"


def test_timed_out_child_stops_at_its_next_step():
    """When the delegation's own timeout fires, the child must stop
    instead of running on in the background until max_steps."""
    recorder: list = []
    child_model = _SlowModel(AlwaysToolModel(), delay_s=0.15)
    registry = build_registry()
    registry.register_tool(
        make_delegate_tool(
            model=child_model,
            registry=build_registry(),
            allowed_tools=["calculator"],
            max_steps=50,
            timeout_s=0.5,
            recorder=recorder,
        )
    )
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "loop"}}]},
            "parent final",
        ]
    )
    result = Agent(model=parent_model, registry=registry).run("delegate")
    tools = tool_messages(result)
    assert tools[0].is_error and "timed out" in tools[0].content
    deadline = time.monotonic() + 5
    while not recorder and time.monotonic() < deadline:
        time.sleep(0.05)
    assert recorder, "the child never stopped"
    child = recorder[0]
    assert child.stop_reason == "budget_exceeded"
    assert child.steps < 10


def test_delegated_child_usage_counts_against_the_parent_budget():
    recorder: list = []
    child_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
            "child answer " + "x" * 4000,  # ~1000 estimated tokens
        ]
    )
    registry = _registry_with_delegate(child_model, ["calculator"], recorder)
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "t"}}]},
            "parent final",
        ]
    )
    result = Agent(model=parent_model, registry=registry).run(
        "delegate", max_tokens_est=500
    )
    child_usage = recorder[0].usage
    assert child_usage.total_tokens_est > 500
    # the parent's own two calls are far below 500 tokens; only the
    # child's spend can trip the budget before the second model call
    assert result.stop_reason == "budget_exceeded"
    assert result.usage.model_calls == 1 + child_usage.model_calls
    assert result.usage.total_tokens_est >= child_usage.total_tokens_est


def test_failed_delegation_still_reports_child_usage():
    recorder: list = []
    child_model = ScriptedModel(
        [{"tool_calls": [{"name": "calculator", "arguments": {"expression": "1"}}]}] * 10
    )
    registry = _registry_with_delegate(child_model, ["calculator"], recorder, max_steps=2)
    parent_model = ScriptedModel(
        [
            {"tool_calls": [{"name": "delegate_task", "arguments": {"task": "t"}}]},
            "parent final",
        ]
    )
    result = Agent(model=parent_model, registry=registry).run("delegate")
    assert tool_messages(result)[0].is_error
    assert result.usage.model_calls == 2 + recorder[0].usage.model_calls
