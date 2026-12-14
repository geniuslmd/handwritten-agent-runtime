"""Checkpoint files: validation on load, atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, TypeGuard

from .messages import ROLES

# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

CHECKPOINT_VERSION = 1
# "in_progress": written after each tool turn of a checkpointed run, so
# a crash or a model error never leaves tool calls that already ran
# pending; "model_error": the model failed, resume to try again.
_CHECKPOINT_STOP_REASONS = (
    "awaiting_approval",
    "max_steps",
    "budget_exceeded",
    "model_error",
    "in_progress",
)


class CheckpointError(ValueError):
    """A checkpoint file is unreadable, malformed or inconsistent."""


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_call(raw: Any, where: str) -> None:
    if not isinstance(raw, dict):
        raise CheckpointError(f"{where}: expected an object")
    if not isinstance(raw.get("id"), str) or not raw["id"]:
        raise CheckpointError(f"{where}: id must be a non-empty string")
    if not isinstance(raw.get("name"), str) or not raw["name"]:
        raise CheckpointError(f"{where}: name must be a non-empty string")
    if not isinstance(raw.get("arguments", {}), dict):
        raise CheckpointError(f"{where}: arguments must be an object")


def validate_checkpoint(data: Any) -> dict[str, Any]:
    """Check a checkpoint's structure and internal consistency.

    Returns ``data`` unchanged, or raises :class:`CheckpointError`.
    Besides shapes and types, it checks that every pending call is one
    of the tool calls of the final assistant message — exactly as the
    model requested it, still unanswered — so that resuming can only
    execute what the paused run actually asked for.
    """
    if not isinstance(data, dict):
        raise CheckpointError("checkpoint must be a JSON object")
    if data.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError(
            f"unsupported checkpoint version {data.get('version')!r} "
            f"(expected {CHECKPOINT_VERSION})"
        )
    if data.get("stop_reason") not in _CHECKPOINT_STOP_REASONS:
        raise CheckpointError(
            f"unexpected stop_reason {data.get('stop_reason')!r}"
        )
    steps_used = data.get("steps_used")
    if not _is_int(steps_used) or steps_used < 0:
        raise CheckpointError("steps_used must be a non-negative integer")
    pending_step = data.get("pending_step")
    if pending_step is not None and (not _is_int(pending_step) or pending_step < 0):
        raise CheckpointError("pending_step must be a non-negative integer or null")
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise CheckpointError("messages must be a list")
    for n, raw in enumerate(messages):
        if not isinstance(raw, dict):
            raise CheckpointError(f"messages[{n}]: expected an object")
        if raw.get("role") not in ROLES:
            raise CheckpointError(f"messages[{n}]: unknown role {raw.get('role')!r}")
        if not isinstance(raw.get("content", ""), str):
            raise CheckpointError(f"messages[{n}]: content must be a string")
        calls = raw.get("tool_calls", [])
        if not isinstance(calls, list):
            raise CheckpointError(f"messages[{n}]: tool_calls must be a list")
        for k, call in enumerate(calls):
            _check_call(call, f"messages[{n}].tool_calls[{k}]")
        if raw.get("tool_call_id") is not None and not isinstance(
            raw["tool_call_id"], str
        ):
            raise CheckpointError(f"messages[{n}]: tool_call_id must be a string")
    trace = data.get("trace")
    if not isinstance(trace, list) or not all(
        isinstance(span, dict) and isinstance(span.get("kind"), str)
        for span in trace
    ):
        raise CheckpointError("trace must be a list of span objects")
    usage = data.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise CheckpointError("usage must be an object or null")
        for key in ("model_calls", "prompt_tokens_est", "completion_tokens_est"):
            value = usage.get(key, 0)
            if not _is_int(value) or value < 0:
                raise CheckpointError(f"usage.{key} must be a non-negative integer")
        duration = usage.get("duration_ms", 0.0)
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not duration >= 0
        ):
            raise CheckpointError("usage.duration_ms must be a non-negative number")
    pending = data.get("pending_calls", [])
    if not isinstance(pending, list):
        raise CheckpointError("pending_calls must be a list")
    for k, call in enumerate(pending):
        _check_call(call, f"pending_calls[{k}]")
    awaiting = data.get("awaiting_approval")
    if awaiting is not None and (
        not isinstance(awaiting, list)
        or not all(isinstance(i, str) for i in awaiting)
        or not set(awaiting) <= {c["id"] for c in pending}
    ):
        raise CheckpointError(
            "awaiting_approval must be a list of pending call ids"
        )
    if pending:
        if data["stop_reason"] != "awaiting_approval":
            raise CheckpointError(
                "pending_calls present but stop_reason is not awaiting_approval"
            )
        last = messages[-1] if messages else {}
        if last.get("role") != "assistant":
            raise CheckpointError(
                "pending calls must answer the final assistant message"
            )
        requested = {
            c["id"]: (c["name"], c.get("arguments", {}))
            for c in last.get("tool_calls", [])
        }
        ids = [c["id"] for c in pending]
        if len(set(ids)) != len(ids):
            raise CheckpointError("pending call ids are not unique")
        for call in pending:
            if requested.get(call["id"]) != (call["name"], call.get("arguments", {})):
                raise CheckpointError(
                    f"pending call {call['id']!r} does not match a tool call "
                    "of the final assistant message"
                )
    return data


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read and validate a checkpoint written by a paused/exhausted run.

    Raises :class:`CheckpointError` if the file is not valid JSON or
    fails :func:`validate_checkpoint`.
    """
    path = Path(path)
    if not path.exists() and consumed_path(path).exists():
        raise CheckpointError(
            f"checkpoint {path} was already resumed; a checkpoint can be "
            f"resumed once (the consumed copy is {consumed_path(path).name})"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    return validate_checkpoint(data)


def consumed_path(path: str | Path) -> Path:
    """Where :func:`claim_checkpoint` moves a checkpoint it resumes."""
    path = Path(path)
    return path.with_name(path.name + ".consumed")


def claim_checkpoint(path: str | Path, loaded: dict[str, Any]) -> Path:
    """Take a checkpoint out of circulation before resuming it.

    The file is renamed to :func:`consumed_path` with ``os.replace``,
    which is atomic: when several resumes race, exactly one rename
    succeeds and the others get :class:`CheckpointError`, so pending
    tool calls run at most once. ``loaded`` is the content the caller
    read earlier; if the claimed file differs (it was rewritten in
    between), the claim is undone where possible and refused. Returns
    the consumed path.
    """
    path = Path(path)
    claimed = consumed_path(path)
    try:
        os.replace(path, claimed)
    except FileNotFoundError:
        raise CheckpointError(
            f"checkpoint {path} was already resumed; a checkpoint can be "
            "resumed once"
        ) from None
    try:
        current = json.loads(claimed.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        current = None
    if current != loaded:
        try:  # put it back unless a newer checkpoint took its place
            os.link(claimed, path)
            os.unlink(claimed)
        except OSError:
            pass
        raise CheckpointError(
            f"checkpoint {path} changed while it was being resumed; "
            "load it again"
        )
    return claimed


def write_checkpoint_file(path: str | Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` atomically.

    The JSON goes to a temp file in the same directory, is fsynced, and
    is ``os.replace()``d over the target: a crash at any point leaves
    either the old checkpoint or the new one, never a truncated mix.
    """
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


__all__ = [
    "CHECKPOINT_VERSION",
    "CheckpointError",
    "claim_checkpoint",
    "consumed_path",
    "load_checkpoint",
    "validate_checkpoint",
    "write_checkpoint_file",
]
