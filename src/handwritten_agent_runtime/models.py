"""Model implementations for the hand-written runtime.

Implementations of the ``Model`` protocol from :mod:`handwritten_agent_runtime.runtime`:

- :class:`ScriptedModel` — deterministic; replays a fixed script of
  responses. Used by the tests and the offline demo so behaviour is
  reproducible without any network or LLM.
- :class:`OllamaModel` — talks to a local Ollama server using only the
  standard library (``urllib``), sending the tool specs in Ollama's
  ``/api/chat`` format and parsing its ``tool_calls`` back.
- :class:`RecordingModel` / :class:`ReplayModel` — trajectory
  record & replay. The recording wrapper captures every request
  (messages + tool specs) and response of a run into a JSON
  *cassette*; the replay model plays a cassette back, so a run that
  originally needed a live model becomes a deterministic offline
  test. In strict mode the replay asserts each incoming request
  matches the recorded one exactly — a mismatch means the runtime's
  behaviour drifted from the recording, which is precisely what a
  regression test should catch.
"""

from __future__ import annotations

import json
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .runtime import Message, Model, ModelResponse, ToolCall

CASSETTE_VERSION = 1


class ReplayMismatchError(RuntimeError):
    """A replayed run diverged from its cassette (strict mode), or
    the cassette ran out of recorded responses."""

    # Deterministic: retrying the same request cannot fix it.
    transient = False


def _response_to_dict(response: ModelResponse) -> dict[str, Any]:
    return {
        "content": response.content,
        "tool_calls": [
            {"id": c.id, "name": c.name, "arguments": c.arguments}
            for c in response.tool_calls
        ],
    }


def _response_from_dict(data: dict[str, Any]) -> ModelResponse:
    return ModelResponse(
        content=data.get("content", "") or "",
        tool_calls=[
            ToolCall(
                id=c.get("id", f"replay-{i}"),
                name=c.get("name", ""),
                arguments=c.get("arguments", {}),
            )
            for i, c in enumerate(data.get("tool_calls", []))
        ],
    )


class RecordingModel:
    """Wraps another model and records every exchange to a cassette.

    The cassette is plain JSON::

        {"version": 1,
         "records": [{"request": {"messages": [...], "tool_specs": [...]},
                      "response": {"content": ..., "tool_calls": [...]}}]}

    Messages are stored in :meth:`Message.to_dict` shape, so a
    cassette round-trips exactly through :class:`ReplayModel`. An
    optional ``meta`` dict (for example ``{"source": "scripted"}``) is
    saved alongside, so a cassette says where its responses came from.
    """

    def __init__(
        self,
        inner: Model,
        path: str | Path | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.inner = inner
        self.path = Path(path) if path is not None else None
        self.meta = dict(meta or {})
        self.records: list[dict[str, Any]] = []

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        response = self.inner.complete(messages, tool_specs)
        self.records.append(
            {
                "request": {
                    "messages": [m.to_dict() for m in messages],
                    "tool_specs": tool_specs,
                },
                "response": _response_to_dict(response),
            }
        )
        if self.path is not None:
            self.save(self.path)
        return response

    def cassette(self) -> dict[str, Any]:
        data: dict[str, Any] = {"version": CASSETTE_VERSION}
        if self.meta:
            data["meta"] = self.meta
        data["records"] = self.records
        return data

    def save(self, path: str | Path) -> None:
        target = Path(path)
        if target.parent and str(target.parent) not in ("", "."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.cassette(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class ReplayModel:
    """Plays a cassette back as a model.

    ``source`` is a cassette dict or a path to one. With
    ``strict=True`` (the default) every incoming request must equal
    the recorded request — same messages, same tool specs — or
    :class:`ReplayMismatchError` is raised naming the first
    difference. With ``strict=False`` the recorded responses are
    served in order regardless of the requests. Running past the end
    of the cassette is an error in both modes: there is no recorded
    response to serve.
    """

    def __init__(
        self, source: str | Path | dict[str, Any], strict: bool = True
    ) -> None:
        if isinstance(source, (str, Path)):
            data = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            data = source
        if int(data.get("version", 0)) != CASSETTE_VERSION:
            raise ValueError(
                f"unsupported cassette version: {data.get('version')!r}"
            )
        self._records: list[dict[str, Any]] = list(data.get("records", []))
        self.meta: dict[str, Any] = dict(data.get("meta") or {})
        self.strict = strict
        self._index = 0

    @property
    def remaining(self) -> int:
        return len(self._records) - self._index

    def assert_finished(self) -> None:
        """Raise if recorded responses were left unplayed."""
        if self.remaining:
            raise ReplayMismatchError(
                f"cassette not exhausted: {self.remaining} recorded "
                "response(s) were never requested"
            )

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        if self._index >= len(self._records):
            raise ReplayMismatchError(
                f"cassette exhausted: the run asked for response "
                f"#{self._index + 1} but only {len(self._records)} "
                "were recorded"
            )
        record = self._records[self._index]
        self._index += 1
        if self.strict:
            self._assert_matches(record["request"], messages, tool_specs)
        return _response_from_dict(record["response"])

    def _assert_matches(
        self,
        recorded: dict[str, Any],
        messages: list[Message],
        tool_specs: list[dict[str, Any]],
    ) -> None:
        step = self._index  # 1-based, already incremented
        actual_messages = [m.to_dict() for m in messages]
        expected_messages = recorded.get("messages", [])
        if actual_messages != expected_messages:
            for i, (actual, expected) in enumerate(
                zip(actual_messages, expected_messages, strict=False)
            ):
                if actual != expected:
                    raise ReplayMismatchError(
                        f"cassette mismatch at call {step}, message {i}: "
                        f"recorded {expected!r} != actual {actual!r}"
                    )
            raise ReplayMismatchError(
                f"cassette mismatch at call {step}: recorded "
                f"{len(expected_messages)} message(s), actual run sent "
                f"{len(actual_messages)}"
            )
        if tool_specs != recorded.get("tool_specs", []):
            raise ReplayMismatchError(
                f"cassette mismatch at call {step}: tool specs differ "
                "from the recording"
            )


class TransientModelError(RuntimeError):
    """A temporary model failure (rate limit, flaky network, ...).

    ScriptedModel raises this to simulate transient errors so the
    runtime's bounded retry can be tested deterministically. Model
    implementations can raise it (or set ``transient = True`` on their
    own exception) to mark an error as worth retrying.
    """

    transient = True


class ScriptedModel:
    """Replays scripted responses in order.

    Each script entry is either a plain string (a final text answer) or a
    dict ``{"tool_calls": [{"name": ..., "arguments": {...}}, ...],
    "content": "..."}``. When the script runs out, the model answers with
    ``fallback`` (a plain final answer) instead of raising, which keeps
    tests focused on the loop rather than on script bookkeeping.
    """

    def __init__(
        self,
        script: list[Any],
        fallback: str = "(script exhausted)",
        fail_times: int = 0,
    ) -> None:
        self._script = list(script)
        self._fallback = fallback
        self._fail_times = fail_times
        self.calls: list[list[Message]] = []  # history seen, for assertions

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        self.calls.append(list(messages))
        if self._fail_times > 0:
            self._fail_times -= 1
            raise TransientModelError("simulated transient model failure")
        if not self._script:
            return ModelResponse(content=self._fallback)
        item = self._script.pop(0)
        if isinstance(item, str):
            return ModelResponse(content=item)
        calls = []
        for i, raw in enumerate(item.get("tool_calls", [])):
            calls.append(
                ToolCall(
                    id=raw.get("id", f"call-{len(self.calls)}-{i}"),
                    name=raw["name"],
                    arguments=raw.get("arguments", {}),
                )
            )
        return ModelResponse(content=item.get("content", ""), tool_calls=calls)


class AlwaysToolModel:
    """A model that requests a tool call forever (for max_steps tests)."""

    def __init__(self, tool_name: str = "calculator", expression: str = "1+1") -> None:
        self.tool_name = tool_name
        self.expression = expression
        self.n = 0

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        self.n += 1
        return ModelResponse(
            tool_calls=[
                ToolCall(
                    id=f"loop-{self.n}",
                    name=self.tool_name,
                    arguments={"expression": self.expression},
                )
            ]
        )


class OllamaModel:
    """Calls a local Ollama server's /api/chat endpoint with tools.

    ``options`` are Ollama's sampling options (``temperature``,
    ``seed``, ``top_p``, ``num_ctx``, ...), sent with every request
    exactly as given. ``None`` (the default) sends none: the model's
    own parameters (its Modelfile ``PARAMETER`` lines) and then Ollama's
    built-in defaults apply. :meth:`describe` records which those were.
    """

    def __init__(
        self,
        model: str = "qwen2.5:3b-instruct",
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.options = dict(options) if options is not None else None

    # -- protocol ----------------------------------------------------------

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [self._message_to_ollama(m) for m in messages],
            "tools": [self._spec_to_ollama(s) for s in tool_specs],
        }
        if self.options is not None:
            payload["options"] = dict(self.options)
        data = self._post_json("/api/chat", payload)
        message = data.get("message", {})
        calls: list[ToolCall] = []
        for i, raw in enumerate(message.get("tool_calls") or []):
            fn = raw.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):  # some models emit a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            # Ollama does not assign call ids; make them unique per call
            # so an approval decision keyed by id can only ever match
            # the call it was made for (a per-turn counter would repeat).
            calls.append(
                ToolCall(
                    id=f"ollama-{uuid.uuid4().hex[:16]}-{i}",
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )
        return ModelResponse(content=message.get("content", "") or "", tool_calls=calls)

    def describe(self) -> dict[str, Any]:
        """What exactly answers the requests, for the eval record.

        The sampling options sent (``{}`` when none: then
        ``model_parameters``, the model's Modelfile parameters from
        ``/api/show``, and Ollama's built-in defaults for
        ``ollama_version`` apply), the model's digest (``/api/tags``), its
        details (family, parameter size, quantization) and the server's
        version (``/api/version``). A lookup that fails leaves its
        fields None and is listed under ``errors``; it never raises.
        """
        info: dict[str, Any] = {
            "model": self.model,
            "base_url": self.base_url,
            "sampling_options": dict(self.options or {}),
            "sampling_options_source": (
                "explicit" if self.options else
                "none sent: model_parameters, then Ollama's built-in defaults"
            ),
            "ollama_version": None,
            "model_digest": None,
            "model_details": None,
            "model_parameters": None,
            "errors": [],
        }
        try:
            info["ollama_version"] = self._get_json("/api/version").get("version")
        except Exception as exc:
            info["errors"].append(f"/api/version: {type(exc).__name__}: {exc}")
        try:
            for entry in self._get_json("/api/tags").get("models") or []:
                if self.model in (entry.get("name"), entry.get("model")):
                    info["model_digest"] = entry.get("digest")
                    break
            else:
                info["errors"].append(f"/api/tags: {self.model} not listed")
        except Exception as exc:
            info["errors"].append(f"/api/tags: {type(exc).__name__}: {exc}")
        try:
            show = self._post_json("/api/show", {"model": self.model, "name": self.model})
            info["model_details"] = show.get("details")
            info["model_parameters"] = _parse_parameters(show.get("parameters") or "")
        except Exception as exc:
            info["errors"].append(f"/api/show: {type(exc).__name__}: {exc}")
        return info

    # -- helpers -----------------------------------------------------------

    def _get_json(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(
            self.base_url + path, timeout=self.timeout_s
        ) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _message_to_ollama(message: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_calls:
            out["tool_calls"] = [
                {
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments,
                    }
                }
                for c in message.tool_calls
            ]
        return out

    @staticmethod
    def _spec_to_ollama(spec: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }


def _parse_parameters(text: str) -> dict[str, Any]:
    """Ollama's ``/api/show`` ``parameters`` text (one ``name value``
    per line, a name may repeat, e.g. ``stop``) as a dict; repeated
    names become lists, values stay strings."""
    out: dict[str, Any] = {}
    for line in text.splitlines():
        name, _, value = line.strip().partition(" ")
        if not name:
            continue
        value = value.strip()
        if name in out:
            prior = out[name]
            out[name] = (prior if isinstance(prior, list) else [prior]) + [value]
        else:
            out[name] = value
    return out


__all__ = [
    "AlwaysToolModel",
    "CASSETTE_VERSION",
    "OllamaModel",
    "RecordingModel",
    "ReplayMismatchError",
    "ReplayModel",
    "ScriptedModel",
    "TransientModelError",
]
