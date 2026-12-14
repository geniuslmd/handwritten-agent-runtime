"""Model errors: only transient ones are retried, and every retry is
reported, including when the run finally ends in model_error."""

from __future__ import annotations

import io
import urllib.error

import pytest

from handwritten_agent_runtime.models import ScriptedModel, TransientModelError
from handwritten_agent_runtime.runtime import Agent, is_transient_model_error
from handwritten_agent_runtime.tools import build_registry


class _RaisingModel:
    def __init__(self, exc: BaseException, then: str | None = None) -> None:
        self.exc = exc
        self.then = then
        self.calls = 0

    def complete(self, messages, tool_specs):
        from handwritten_agent_runtime.runtime import ModelResponse

        self.calls += 1
        if self.then is not None and self.calls > 1:
            return ModelResponse(content=self.then)
        raise self.exc


def _agent(model, retries: int = 2) -> Agent:
    return Agent(
        model=model, registry=build_registry(), model_retries=retries, retry_backoff_s=0
    )


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "status", {}, io.BytesIO(b""))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "exc, transient",
    [
        (TransientModelError("x"), True),
        (_http_error(429), True),
        (_http_error(503), True),
        (_http_error(400), False),
        (_http_error(401), False),
        (urllib.error.URLError("refused"), True),
        (ConnectionResetError(), True),
        (TimeoutError(), True),
        (KeyError("message"), False),
        (ValueError("bad json"), False),
    ],
)
def test_default_classifier(exc, transient):
    assert is_transient_model_error(exc) is transient


def test_non_transient_error_is_not_retried():
    model = _RaisingModel(KeyError("message"), then="never")
    result = _agent(model).run("hi")
    assert result.stop_reason == "model_error"
    assert model.calls == 1
    stop = [e for e in result.trace if e.kind == "stop"][-1]
    assert stop.data["transient"] is False
    assert "not retried" in stop.detail


def test_transient_error_is_retried_then_recovers():
    model = _RaisingModel(TransientModelError("busy"), then="recovered")
    result = _agent(model).run("hi")
    assert result.stop_reason == "final_answer"
    assert model.calls == 2


def test_retry_events_are_emitted_when_the_run_ends_in_model_error():
    agent = _agent(ScriptedModel(["never"], fail_times=10), retries=2)
    kinds = [e.kind for e in agent.run_events("hi")]
    assert kinds == ["run_started", "model_retry", "model_retry", "run_stopped"]


def test_custom_classifier_is_used():
    agent = Agent(
        model=_RaisingModel(KeyError("x"), then="ok"),
        registry=build_registry(),
        retry_backoff_s=0,
        is_transient_error=lambda exc: True,
    )
    assert agent.run("hi").stop_reason == "final_answer"
