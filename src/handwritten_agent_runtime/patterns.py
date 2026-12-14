"""Execution patterns built on top of the core loop.

The core :class:`~handwritten_agent_runtime.runtime.Agent` implements one pattern — the
ReAct loop. This module adds three higher-level patterns that current
frameworks treat as distinct execution shapes, each built *on* the core
rather than inside it:

- **Plan-and-Execute** (:class:`PlanExecutor`): a planning call produces
  a JSON plan; each step runs as its own sub-run with a fresh context;
  one failed step triggers exactly one replan; a final synthesis call
  writes the answer.
- **Evaluator-Optimizer** (:class:`EvaluatorOptimizer`): a generator
  produces a candidate, an evaluator call scores it as JSON
  ``{score, feedback}``, and below-threshold candidates are regenerated
  with the feedback appended. Exhaustion returns the best candidate
  seen, with its score — never a silent failure.
- **Sub-agent delegation** (:func:`make_delegate_tool`): a tool the
  parent agent can call to hand a self-contained subtask to a child
  runtime with an isolated context and a restricted tool subset. Only
  the child's final answer comes back; the parent's trace records one
  delegation span carrying the child's step count.

Everything here is standard library only, and every pattern records its
own :class:`~handwritten_agent_runtime.runtime.TraceEvent` spans so a run stays auditable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from .runtime import (
    Agent,
    ApprovalCallback,
    ContextPolicy,
    Message,
    Model,
    Tool,
    ToolRegistry,
    TraceEvent,
    trace_to_json,
)

# ---------------------------------------------------------------------------
# JSON extraction (models rarely return bare JSON)
# ---------------------------------------------------------------------------


def extract_json(text: str) -> Any:
    """Best-effort extraction of a JSON value from model output.

    Tries the whole text first, then strips code fences, then falls
    back to the outermost ``{...}`` / ``[...]`` span. Returns None when
    nothing parses — callers treat that as data, not an exception.
    """
    if not text:
        return None
    candidates = [text.strip()]
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        inner = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        )
        candidates.append(inner.strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _parse_plan(content: str) -> Optional[list[str]]:
    """Parse a planning response into a list of step strings, or None."""
    data = extract_json(content)
    steps: Any = None
    if isinstance(data, list):
        steps = data
    elif isinstance(data, dict) and isinstance(data.get("steps"), list):
        steps = data["steps"]
    if not steps:
        return None
    plan = [str(s).strip() for s in steps if str(s).strip()]
    return plan or None


# ---------------------------------------------------------------------------
# Plan-and-Execute
# ---------------------------------------------------------------------------


@dataclass
class StepOutcome:
    step: str
    status: str  # "ok" | "failed"
    result: Optional[str]
    stop_reason: str  # the sub-run's stop reason


@dataclass
class PlanExecuteResult:
    answer: Optional[str]
    stop_reason: str  # "final_answer" | "step_failed" | "model_error"
    plan: list[str]  # the initial plan, as produced by the planner
    steps: list[StepOutcome]
    replans: int
    trace: list[TraceEvent]

    def trace_json(self, indent: int = 2) -> str:
        return trace_to_json(self.trace, indent=indent)


_PLAN_PROMPT = (
    "You are planning how to complete a task. Break it into a short "
    "list of concrete steps (2 to 6). Reply with ONLY a JSON array of "
    "step strings, for example: [\"step one\", \"step two\"].\n\n"
    "Task: {task}"
)

_REPLAN_PROMPT = (
    "You are revising a plan partway through execution. Reply with "
    "ONLY a JSON array of step strings for the REMAINING work.\n\n"
    "Task: {task}\n\nCompleted steps:\n{completed}\n\n"
    "The step \"{failed}\" just failed ({reason}). Plan the remaining "
    "work so the task can still be completed."
)

_STEP_PROMPT = (
    "Overall task: {task}\n\nResults so far:\n{so_far}\n\n"
    "Current step: {step}\n\nDo this step now, using tools if needed. "
    "Reply with the result of this step only."
)

_SYNTHESIS_PROMPT = (
    "Task: {task}\n\nStep results:\n{results}\n\n"
    "Write the final answer to the task using these step results."
)


class PlanExecutor:
    """Plan-and-Execute on top of the core agent loop.

    The same model serves as planner, step executor and synthesizer;
    each step executes as an independent :class:`Agent` run whose
    context contains only the overall task, the results accumulated so
    far, and the step itself.
    """

    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        step_max_steps: int = 6,
        tool_timeout_s: float = 10.0,
        approval_callback: Optional[ApprovalCallback] = None,
        context_policy: Optional[ContextPolicy] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.model = model
        self.registry = registry
        self.step_max_steps = step_max_steps
        self.tool_timeout_s = tool_timeout_s
        self.approval_callback = approval_callback
        self.context_policy = context_policy
        self.system_prompt = system_prompt

    def run(self, task: str) -> PlanExecuteResult:
        trace: list[TraceEvent] = []
        span_no = 0

        def span(kind: str, detail: str, data: Optional[dict] = None,
                 status: str = "ok", name: str = "") -> None:
            nonlocal span_no
            span_no += 1
            trace.append(
                TraceEvent(
                    kind,
                    detail,
                    data or {},
                    step=span_no,
                    name=name,
                    status=status,
                )
            )

        try:
            plan = self._make_plan(
                _PLAN_PROMPT.format(task=task), span, fallback=[task]
            )
        except Exception as exc:  # model itself unreachable
            span("stop", f"planning call failed: {exc}",
                 {"stop_reason": "model_error"}, status="error")
            return PlanExecuteResult(
                answer=None, stop_reason="model_error", plan=[],
                steps=[], replans=0, trace=trace,
            )

        outcomes: list[StepOutcome] = []
        replans = 0
        failed_unrecovered = False
        remaining = list(plan)
        idx = 0
        while idx < len(remaining):
            step_text = remaining[idx]
            outcome = self._run_step(task, outcomes, step_text, trace, span)
            outcomes.append(outcome)
            if outcome.status == "failed":
                if replans >= 1:
                    failed_unrecovered = True
                    break
                replans += 1
                completed = "\n".join(
                    f"- {o.step} -> {o.result}" for o in outcomes
                    if o.status == "ok"
                ) or "(none)"
                try:
                    new_plan = self._make_plan(
                        _REPLAN_PROMPT.format(
                            task=task,
                            completed=completed,
                            failed=step_text,
                            reason=outcome.stop_reason,
                        ),
                        span,
                        fallback=list(remaining[idx:]),
                    )
                except Exception as exc:
                    span("stop", f"replanning call failed: {exc}",
                         {"stop_reason": "model_error"}, status="error")
                    return PlanExecuteResult(
                        answer=None, stop_reason="model_error", plan=plan,
                        steps=outcomes, replans=replans, trace=trace,
                    )
                span(
                    "replan",
                    f"replanned after failed step {step_text!r}: {new_plan}",
                    {"steps": new_plan, "failed_step": step_text},
                    name="planner",
                )
                remaining = new_plan
                idx = 0
                continue
            idx += 1

        results_text = "\n".join(
            f"- {o.step} -> "
            + (o.result if o.status == "ok" else f"FAILED ({o.stop_reason})")
            for o in outcomes
        ) or "(no steps executed)"
        try:
            response = self.model.complete(
                [
                    Message(
                        role="user",
                        content=_SYNTHESIS_PROMPT.format(
                            task=task, results=results_text
                        ),
                    )
                ],
                [],
            )
        except Exception as exc:
            span("stop", f"synthesis call failed: {exc}",
                 {"stop_reason": "model_error"}, status="error")
            return PlanExecuteResult(
                answer=None, stop_reason="model_error", plan=plan,
                steps=outcomes, replans=replans, trace=trace,
            )
        span("synthesis", "final answer synthesized from step results",
             {"steps_completed": len(outcomes)}, name="synthesizer")
        stop_reason = "step_failed" if failed_unrecovered else "final_answer"
        span("stop", f"plan-and-execute finished: {stop_reason}",
             {"stop_reason": stop_reason},
             status="error" if failed_unrecovered else "ok")
        return PlanExecuteResult(
            answer=response.content,
            stop_reason=stop_reason,
            plan=plan,
            steps=outcomes,
            replans=replans,
            trace=trace,
        )

    # -- internals -----------------------------------------------------------

    def _make_plan(
        self, prompt: str, span, fallback: list[str]
    ) -> list[str]:
        """One planning call (plus one retry on unparseable output).

        If the planner's output cannot be parsed even after the retry,
        ``fallback`` is used and the substitution is recorded in the
        trace — a degraded plan, never a crash.
        """
        response = self.model.complete([Message(role="user", content=prompt)], [])
        plan = _parse_plan(response.content)
        if plan is None:
            retry = self.model.complete(
                [
                    Message(role="user", content=prompt),
                    Message(role="assistant", content=response.content),
                    Message(
                        role="user",
                        content="That was not a JSON array of step strings. "
                        "Reply with ONLY the JSON array.",
                    ),
                ],
                [],
            )
            plan = _parse_plan(retry.content)
        if plan is None:
            span("plan", "planner output was not parseable; using the "
                 f"fallback plan {fallback}", {"fallback": True,
                 "steps": fallback}, status="error", name="planner")
            return list(fallback)
        span("plan", f"plan: {plan}", {"steps": plan}, name="planner")
        return plan

    def _run_step(
        self,
        task: str,
        prior: list[StepOutcome],
        step_text: str,
        trace: list[TraceEvent],
        span,
    ) -> StepOutcome:
        so_far = "\n".join(
            f"- {o.step} -> "
            + (o.result if o.status == "ok" else f"FAILED ({o.stop_reason})")
            for o in prior
        ) or "(nothing yet)"
        agent = Agent(
            model=self.model,
            registry=self.registry,
            max_steps=self.step_max_steps,
            tool_timeout_s=self.tool_timeout_s,
            approval_callback=self.approval_callback,
            context_policy=self.context_policy,
        )
        result = agent.run(
            _STEP_PROMPT.format(task=task, so_far=so_far, step=step_text),
            system_prompt=self.system_prompt,
        )
        trace.extend(result.trace)
        ok = result.stop_reason == "final_answer" and result.answer is not None
        outcome = StepOutcome(
            step=step_text,
            status="ok" if ok else "failed",
            result=result.answer if ok else None,
            stop_reason=result.stop_reason,
        )
        span(
            "plan_step",
            f"step {step_text!r}: {outcome.status} "
            f"({result.stop_reason}, {result.steps} sub-steps)",
            {
                "step": step_text,
                "status": outcome.status,
                "stop_reason": result.stop_reason,
                "sub_steps": result.steps,
            },
            status="ok" if ok else "error",
            name=step_text[:40],
        )
        return outcome


# ---------------------------------------------------------------------------
# Evaluator-Optimizer
# ---------------------------------------------------------------------------


@dataclass
class Evaluation:
    score: float
    feedback: str
    raw: str  # the evaluator's raw output, kept for audit
    parse_ok: bool


@dataclass
class EvaluatorResult:
    answer: Optional[str]
    score: Optional[float]
    stop_reason: str  # "accepted" | "max_iterations" | "model_error"
    iterations: int
    evaluations: list[Evaluation] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)

    def trace_json(self, indent: int = 2) -> str:
        return trace_to_json(self.trace, indent=indent)


_EVAL_PROMPT = (
    "Evaluate the candidate answer against the task. Reply with ONLY "
    "a JSON object of the form {{\"score\": <number between 0 and 1>, "
    "\"feedback\": \"<what is wrong, missing, or could be better>\"}}.\n\n"
    "Task: {task}\n\nCandidate answer:\n{candidate}"
)

_RETRY_PROMPT = (
    "{task}\n\nPrevious attempt:\n{previous}\n\nEvaluator feedback:\n"
    "{feedback}\n\nWrite an improved version that addresses the feedback."
)


class EvaluatorOptimizer:
    """Generate → evaluate → regenerate-with-feedback, on the core model.

    The evaluator is a separate model call (``evaluator_model`` when
    given, else the same model) whose output must be JSON
    ``{"score": 0..1, "feedback": str}``. Malformed evaluator output is
    scored 0 with the raw text preserved — it degrades the loop, it
    does not crash it.
    """

    def __init__(
        self,
        model: Model,
        evaluator_model: Optional[Model] = None,
        threshold: float = 0.8,
        max_iterations: int = 3,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.model = model
        self.evaluator_model = evaluator_model or model
        self.threshold = threshold
        self.max_iterations = max_iterations

    def run(self, task: str) -> EvaluatorResult:
        trace: list[TraceEvent] = []
        evaluations: list[Evaluation] = []
        best_answer: Optional[str] = None
        best_score: Optional[float] = None
        previous: Optional[str] = None
        feedback: Optional[str] = None

        for iteration in range(1, self.max_iterations + 1):
            if previous is None or feedback is None:
                gen_prompt = task
            else:
                gen_prompt = _RETRY_PROMPT.format(
                    task=task, previous=previous, feedback=feedback
                )
            try:
                candidate = self.model.complete(
                    [Message(role="user", content=gen_prompt)], []
                ).content
            except Exception as exc:
                trace.append(
                    TraceEvent(
                        "stop",
                        f"generation failed at iteration {iteration}: {exc}",
                        {"stop_reason": "model_error"},
                        step=iteration,
                        status="error",
                    )
                )
                return EvaluatorResult(
                    answer=best_answer, score=best_score,
                    stop_reason="model_error", iterations=iteration - 1,
                    evaluations=evaluations, trace=trace,
                )
            trace.append(
                TraceEvent(
                    "generation",
                    f"iteration {iteration}: candidate generated "
                    f"({len(candidate)} chars)",
                    {"iteration": iteration},
                    step=iteration,
                    name="generator",
                )
            )

            evaluation = self._evaluate(task, candidate, iteration, trace)
            evaluations.append(evaluation)
            if best_score is None or evaluation.score > best_score:
                best_score = evaluation.score
                best_answer = candidate

            if evaluation.score >= self.threshold:
                trace.append(
                    TraceEvent(
                        "stop",
                        f"iteration {iteration}: score "
                        f"{evaluation.score} >= threshold {self.threshold}",
                        {"stop_reason": "accepted"},
                        step=iteration,
                    )
                )
                return EvaluatorResult(
                    answer=candidate, score=evaluation.score,
                    stop_reason="accepted", iterations=iteration,
                    evaluations=evaluations, trace=trace,
                )
            previous = candidate
            feedback = evaluation.feedback

        trace.append(
            TraceEvent(
                "stop",
                f"iterations exhausted; returning best-so-far "
                f"(score {best_score})",
                {"stop_reason": "max_iterations"},
                step=self.max_iterations,
                status="error",
            )
        )
        return EvaluatorResult(
            answer=best_answer, score=best_score,
            stop_reason="max_iterations", iterations=self.max_iterations,
            evaluations=evaluations, trace=trace,
        )

    def _evaluate(
        self, task: str, candidate: str, iteration: int, trace: list[TraceEvent]
    ) -> Evaluation:
        prompt = _EVAL_PROMPT.format(task=task, candidate=candidate)
        try:
            raw = self.evaluator_model.complete(
                [Message(role="user", content=prompt)], []
            ).content
        except Exception as exc:
            raw = ""
            evaluation = Evaluation(
                score=0.0,
                feedback=f"evaluator call failed: {exc}",
                raw=raw,
                parse_ok=False,
            )
            trace.append(
                TraceEvent(
                    "evaluation",
                    f"iteration {iteration}: evaluator call failed: {exc}",
                    {"score": 0.0, "parse_ok": False},
                    step=iteration,
                    name="evaluator",
                    status="error",
                )
            )
            return evaluation
        data = extract_json(raw)
        score: Any = data.get("score") if isinstance(data, dict) else None
        feedback = data.get("feedback") if isinstance(data, dict) else None
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            evaluation = Evaluation(
                score=max(0.0, min(1.0, float(score))),
                feedback=str(feedback) if feedback is not None else "",
                raw=raw,
                parse_ok=True,
            )
            status = "ok"
        else:
            evaluation = Evaluation(
                score=0.0,
                feedback=(
                    "evaluator output was not valid JSON with a numeric "
                    f"score; raw output: {raw[:200]}"
                ),
                raw=raw,
                parse_ok=False,
            )
            status = "error"
        trace.append(
            TraceEvent(
                "evaluation",
                f"iteration {iteration}: score {evaluation.score} "
                f"(parse_ok={evaluation.parse_ok})",
                {
                    "score": evaluation.score,
                    "parse_ok": evaluation.parse_ok,
                    "feedback": evaluation.feedback,
                },
                step=iteration,
                name="evaluator",
                status=status,
            )
        )
        return evaluation


# ---------------------------------------------------------------------------
# Sub-agent delegation
# ---------------------------------------------------------------------------


class DelegationError(RuntimeError):
    """A delegated child run ended without a final answer.

    ``usage`` carries the child's usage, so the parent can still count
    what the failed child spent.
    """

    def __init__(self, message: str, usage: Optional[dict] = None) -> None:
        super().__init__(message)
        self.usage = usage


def make_delegate_tool(
    *,
    model: Model,
    registry: ToolRegistry,
    allowed_tools: list[str],
    max_steps: int = 6,
    tool_timeout_s: float = 10.0,
    timeout_s: float = 300.0,
    name: str = "delegate_task",
    system_prompt: Optional[str] = None,
    recorder: Optional[list] = None,
) -> Tool:
    """Build a tool that delegates a subtask to an isolated child run.

    The child gets a fresh context (only the task text — none of the
    parent's messages) and a registry restricted to ``allowed_tools``.
    Only the child's final answer returns to the parent, as the tool
    result; the parent trace's span for the call records the child's
    step count and stop reason via the runtime's ``trace_data``
    convention. If the child does not reach a final answer, the tool
    raises, which the parent loop converts into an error tool message —
    the parent survives.

    Timeouts: a child run is many model and tool calls long, so the
    delegate tool carries its own ``timeout_s`` (default 300s) instead
    of inheriting the parent's per-call ``tool_timeout_s``.
    ``tool_timeout_s`` applies to the *child's* tool calls. The child
    also gets ``timeout_s`` as its wall-clock budget, so when the
    parent stops waiting, the child stops itself before its next model
    call (``budget_exceeded``) rather than running on in the
    background until ``max_steps``; at most its in-flight step
    finishes.

    The tool is ``read_only`` only if every delegated tool is, so the
    parent's timeout bookkeeping and write serialization treat a
    delegation that can write as side-effecting.

    Usage: the child's model calls and estimated tokens are reported
    back (``trace_data["usage"]``, or :class:`DelegationError.usage`
    when the child fails) and the parent adds them to its own usage,
    so the parent's ``max_tokens_est`` budget covers its children. A
    child abandoned by a parent-side timeout is not counted: its usage
    is unknown when the parent moves on.

    ``recorder``, when given, collects each child's
    :class:`~handwritten_agent_runtime.runtime.RunResult` for inspection and testing.
    """
    if not timeout_s > 0:
        raise ValueError("timeout_s must be > 0")
    subset = ToolRegistry()
    for tool_name in allowed_tools:
        tool = registry.get(tool_name)
        if tool is None:
            raise ValueError(f"cannot delegate unknown tool: {tool_name!r}")
        subset.register_tool(tool)
    all_read_only = all(subset.get(n).read_only for n in subset.names())

    def delegate_task(task: str) -> dict:
        """Delegate a self-contained subtask to a sub-agent and return its final answer."""
        child = Agent(
            model=model,
            registry=subset,
            max_steps=max_steps,
            tool_timeout_s=tool_timeout_s,
        )
        result = child.run(
            task, system_prompt=system_prompt, max_duration_s=timeout_s
        )
        if recorder is not None:
            recorder.append(result)
        usage = result.usage.to_dict() if result.usage is not None else None
        if result.stop_reason != "final_answer" or result.answer is None:
            raise DelegationError(
                "delegated task did not complete: "
                f"stop_reason={result.stop_reason} after {result.steps} steps",
                usage=usage,
            )
        return {
            "content": result.answer,
            "trace_data": {
                "delegated": True,
                "child_steps": result.steps,
                "child_stop_reason": result.stop_reason,
                "usage": usage,
            },
        }

    return Tool(
        name=name,
        description=(
            "Delegate a self-contained subtask to a sub-agent with an "
            "isolated context and a restricted tool set. Returns the "
            "sub-agent's final answer."
        ),
        parameters={
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
        func=delegate_task,
        read_only=all_read_only,
        timeout_s=timeout_s,
    )


__all__ = [
    "Evaluation",
    "EvaluatorOptimizer",
    "DelegationError",
    "EvaluatorResult",
    "PlanExecuteResult",
    "PlanExecutor",
    "StepOutcome",
    "extract_json",
    "make_delegate_tool",
]
