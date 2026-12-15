"""A live eval run records what produced it: the sampling options sent,
the Ollama version, the model digest, and every tool call."""

from __future__ import annotations

import json

import pytest

from handwritten_agent_runtime.harness import main
from handwritten_agent_runtime.models import ModelResponse, OllamaModel, ToolCall

TASK = {
    "id": "t",
    "prompt": "What is 2 + 2?",
    "tools": ["calculator"],
    "graders": [{"type": "answer_contains", "terms": ["4"]}],
}


def _capture(model: OllamaModel, monkeypatch) -> list[dict]:
    sent: list[dict] = []

    def post(path, payload):
        sent.append(payload)
        return {"message": {"content": "ok"}}

    monkeypatch.setattr(model, "_post_json", post)
    return sent


def test_no_sampling_options_are_sent_unless_given(monkeypatch):
    model = OllamaModel()
    sent = _capture(model, monkeypatch)
    model.complete([], [])
    assert "options" not in sent[0]


def test_given_sampling_options_are_sent_with_every_request(monkeypatch):
    model = OllamaModel(options={"temperature": 0, "seed": 7})
    sent = _capture(model, monkeypatch)
    model.complete([], [])
    model.complete([], [])
    assert [p["options"] for p in sent] == [{"temperature": 0, "seed": 7}] * 2


def _fake_server(model: OllamaModel, monkeypatch) -> None:
    def get(path):
        return {
            "/api/version": {"version": "0.5.7"},
            "/api/tags": {"models": [
                {"name": "other:1b", "digest": "0" * 64},
                {"name": model.model, "model": model.model, "digest": "ab" * 32},
            ]},
        }[path]

    def post(path, payload):
        assert path == "/api/show" and payload["model"] == model.model
        return {
            "details": {"family": "qwen2", "parameter_size": "3.1B",
                        "quantization_level": "Q4_K_M"},
            "parameters": 'temperature 0.7\nstop "<|im_start|>"\nstop "<|im_end|>"',
        }

    monkeypatch.setattr(model, "_get_json", get)
    monkeypatch.setattr(model, "_post_json", post)


def test_describe_records_version_digest_and_default_parameters(monkeypatch):
    model = OllamaModel()
    _fake_server(model, monkeypatch)
    info = model.describe()
    assert info["ollama_version"] == "0.5.7"
    assert info["model_digest"] == "ab" * 32
    assert info["model_details"]["quantization_level"] == "Q4_K_M"
    assert info["model_parameters"] == {
        "temperature": "0.7", "stop": ['"<|im_start|>"', '"<|im_end|>"'],
    }
    assert info["sampling_options"] == {}
    assert "defaults" in info["sampling_options_source"]
    assert info["errors"] == []


def test_describe_never_raises(monkeypatch):
    model = OllamaModel(options={"seed": 1})

    def down(*args):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(model, "_get_json", down)
    monkeypatch.setattr(model, "_post_json", down)
    info = model.describe()
    assert info["model_digest"] is None and info["ollama_version"] is None
    assert len(info["errors"]) == 3
    assert info["sampling_options"] == {"seed": 1}


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The CLI's live path, with a fake OllamaModel."""
    from handwritten_agent_runtime.harness import cli

    made: list[dict] = []

    class FakeOllama(OllamaModel):
        def __init__(self, model, options=None):
            super().__init__(model=model, options=options)
            made.append({"model": model, "options": options})
            _fake_server(self, monkeypatch)
            self.turn = 0

        def complete(self, messages, tool_specs):
            self.turn += 1
            if self.turn == 1 and tool_specs:
                return ModelResponse(
                    tool_calls=[ToolCall("c1", "calculator", {"expression": "2 + 2"})]
                )
            return ModelResponse(content="2 + 2 = 4")

    monkeypatch.setattr(cli, "OllamaModel", FakeOllama)
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [TASK]}), encoding="utf-8")
    argv = [
        "--tasks", str(tasks), "--runs", "2",
        "--report", str(tmp_path / "report.md"),
        "--results", str(tmp_path / "results.json"),
        "--baseline-file", str(tmp_path / "baseline.json"),
    ]
    return argv, tmp_path, made


def test_a_live_run_records_its_environment_and_tool_calls(live):
    argv, tmp_path, made = live
    assert main(argv + ["--baseline", "--options", '{"temperature": 0}']) == 0
    assert {m["options"] == {"temperature": 0} for m in made} == {True}
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    env = results["environment"]
    assert env["model_digest"] == "ab" * 32
    assert env["ollama_version"] == "0.5.7"
    assert env["sampling_options"] == {"temperature": 0}
    assert "measured_at_commit" in results
    runs = results["tasks"]["t"]["runs"]
    assert [r["tool_calls"] for r in runs] == [
        [{"step": 1, "name": "calculator", "arguments": {"expression": "2 + 2"}}]
    ] * 2
    baseline = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["environment"]["model_digest"] == "ab" * 32
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "ab" * 32 in report and "measured at commit" in report


def test_without_options_the_defaults_in_effect_are_recorded(live):
    argv, tmp_path, made = live
    assert main(argv) == 0
    assert {m["options"] is None for m in made} == {True}
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["environment"]["sampling_options"] == {}
    assert results["environment"]["model_parameters"]["temperature"] == "0.7"
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "none sent" in report


@pytest.mark.parametrize("bad", ["{not json", "[1, 2]"])
def test_bad_options_are_refused(live, bad):
    argv, _, made = live
    assert main(argv + ["--options", bad]) == 2
    assert made == []
