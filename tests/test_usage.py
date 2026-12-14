"""Tests for usage accounting and the token budget stop.

Token numbers are the runtime's characters/4 *estimates*; the tests
pin the accounting arithmetic (sums over the actual exchanges, using
the same estimator), not any real tokenizer's counts.
"""

from __future__ import annotations

from handwritten_agent_runtime.harness import run_suite
from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent, Message, ToolRegistry, estimate_tokens

LONG_USER_TEXT = "x" * 400  # ~100 estimated prompt tokens on its own


def _calc_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool()
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression."""
        return "2"

    return registry


SCRIPT = [
    {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]},
    "done",
]


def test_usage_matches_the_actual_exchanges():
    model = ScriptedModel(SCRIPT)
    agent = Agent(model=model, registry=_calc_registry())
    result = agent.run("hello")
    assert result.stop_reason == "final_answer"
    usage = result.usage
    assert usage is not None
    assert usage.model_calls == 2
    # prompt estimates are exactly estimate_tokens over what the
    # model was actually shown, per call
    expected_prompt = sum(estimate_tokens(call) for call in model.calls)
    assert usage.prompt_tokens_est == expected_prompt
    # completion estimates cover the assistant messages produced
    expected_completion = sum(
        estimate_tokens([m]) for m in result.messages if m.role == "assistant"
    )
    assert usage.completion_tokens_est == expected_completion
    assert usage.total_tokens_est == (
        usage.prompt_tokens_est + usage.completion_tokens_est
    )
    assert usage.duration_ms >= 0
    assert usage.to_dict()["total_tokens_est"] == usage.total_tokens_est


def test_budget_stops_before_the_next_model_call():
    model = ScriptedModel(SCRIPT)
    agent = Agent(model=model, registry=_calc_registry())
    result = agent.run(LONG_USER_TEXT, max_tokens_est=50)
    assert result.stop_reason == "budget_exceeded"
    assert result.answer is None
    # the first call always happens; the budget gates the second
    assert len(model.calls) == 1
    assert result.usage is not None
    assert result.usage.model_calls == 1
    assert result.usage.total_tokens_est >= 50
    assert result.steps == 1
    assert any(
        e.kind == "stop" and "budget" in e.detail for e in result.trace
    )


def test_budget_not_hit_runs_to_completion():
    agent = Agent(model=ScriptedModel(SCRIPT), registry=_calc_registry())
    result = agent.run(LONG_USER_TEXT, max_tokens_est=100_000)
    assert result.stop_reason == "final_answer"
    assert result.answer == "done"


def test_budget_stop_is_checkpointed_and_resumable(tmp_path):
    ckpt = tmp_path / "budget.json"
    agent = Agent(
        model=ScriptedModel(SCRIPT),
        registry=_calc_registry(),
        checkpoint_path=ckpt,
    )
    result = agent.run(LONG_USER_TEXT, max_tokens_est=50)
    assert result.stop_reason == "budget_exceeded"
    assert ckpt.exists()

    from handwritten_agent_runtime.runtime import load_checkpoint

    payload = load_checkpoint(ckpt)
    assert payload["stop_reason"] == "budget_exceeded"
    assert payload["usage"]["model_calls"] == 1

    fresh = Agent(
        model=ScriptedModel(["resumed answer"]),
        registry=_calc_registry(),
    )
    resumed = fresh.resume(ckpt, max_tokens_est=100_000)
    assert resumed.stop_reason == "final_answer"
    assert resumed.answer == "resumed answer"
    # usage accumulated across both segments
    assert resumed.usage is not None
    assert resumed.usage.model_calls == 2


def test_harness_reports_average_estimated_tokens():
    task = {
        "id": "t-usage",
        "prompt": "What is 1+1? Use the calculator tool.",
        "tools": ["calculator"],
        "max_steps": 6,
        "graders": [{"type": "answer_contains", "terms": ["2"]}],
    }

    def factory(_task):
        return ScriptedModel([
            {"tool_calls": [{"name": "calculator",
                             "arguments": {"expression": "1 + 1"}}]},
            "The answer is 2.",
        ])

    suite = run_suite([task], factory, runs=2, model_label="scripted")
    task_result = suite.tasks[0]
    assert task_result.pass_rate == 1.0
    assert task_result.avg_tokens_est is not None
    assert task_result.avg_tokens_est > 0
    assert all(r.tokens_est > 0 for r in task_result.runs)
    assert suite.to_dict()["tasks"]["t-usage"]["avg_tokens_est"] > 0
