"""Checkpoint files: validation on load, atomic writes, claiming, and
the owner of an in-progress checkpoint."""

from __future__ import annotations

import glob
import json
import os
import socket
import stat
import tempfile
import time
import uuid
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
    owner = data.get("owner")
    if owner is not None and not isinstance(owner, dict):
        raise CheckpointError("owner must be an object or null")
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
    if not path.exists():
        stale = stale_copies(path)
        if stale:
            raise CheckpointError(
                f"checkpoint {path} was set aside as {stale[-1].name}: its run "
                "stopped with checkpoint_error after a tool turn it could not "
                "record, so that checkpoint predates calls that already ran "
                "and resuming it would run them again. Inspect it, and resume "
                "it by its new name only if that is what you want."
            )
        copies = consumed_copies(path)
        if copies:
            raise CheckpointError(
                f"checkpoint {path} was already resumed; a checkpoint can be "
                f"resumed once (the consumed copy is {copies[-1].name})"
            )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    return validate_checkpoint(data)


def consumed_copies(path: str | Path) -> list[Path]:
    """The consumed copies of ``path`` left by earlier resumes, oldest
    first (their names sort by claim time)."""
    path = Path(path)
    return sorted(path.parent.glob(glob.escape(path.name) + ".consumed-*"))


def stale_copies(path: str | Path) -> list[Path]:
    """The checkpoints set aside as stale at ``path`` (see
    :func:`set_aside_stale`), oldest first."""
    path = Path(path)
    return sorted(path.parent.glob(glob.escape(path.name) + ".stale-*"))


def _new_copy_path(path: Path, kind: str) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    return path.with_name(f"{path.name}.{kind}-{stamp}-{uuid.uuid4().hex[:8]}")


def _new_consumed_path(path: Path) -> Path:
    return _new_copy_path(path, "consumed")


def _owner_run_id(data: Any) -> str | None:
    owner = data.get("owner") if isinstance(data, dict) else None
    run_id = owner.get("run_id") if isinstance(owner, dict) else None
    return run_id if isinstance(run_id, str) else None


def set_aside_stale(path: str | Path, run_id: str) -> tuple[Path | None, str | None]:
    """Take the checkpoint at ``path`` out of circulation if run
    ``run_id`` wrote it, because it no longer describes that run.

    Used when a run executed a tool turn but could not record it: the
    checkpoint on disk predates calls that already ran, and resuming it
    would run them again. The file is renamed to
    ``<name>.stale-<UTC time>-<random>`` (kept, like consumed copies,
    for inspection). Returns ``(path now, error)``: ``(None, None)``
    when there is no checkpoint of this run at ``path``;
    ``(new path, None)`` when it was moved; ``(path, error text)`` when
    it could not be moved and is still resumable at ``path``.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    if _owner_run_id(data) != run_id:
        return None, None
    stale = _new_copy_path(path, "stale")
    try:
        os.replace(path, stale)
    except OSError as exc:
        return path, f"{type(exc).__name__}: {exc}"
    return stale, None


def overwrite_refusal(path: str | Path, allowed_run_ids: set[str | None]) -> str | None:
    """Why the file at ``path`` must not be overwritten by a run, or None.

    A run may replace a checkpoint that one of ``allowed_run_ids`` wrote
    (its own, or the one it resumed); anything else at ``path`` belongs
    to someone else: a checkpoint of another run (a paused run waiting
    for approval would lose its pending calls) or a file that is not a
    checkpoint at all.
    """
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        return f"checkpoint path {target} cannot be read ({exc}); refusing to overwrite it"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if not (isinstance(data, dict) and data.get("version") == CHECKPOINT_VERSION):
        return (
            f"checkpoint path {target} holds a file that is not a "
            "checkpoint; refusing to overwrite it"
        )
    run_id = _owner_run_id(data)
    if run_id in allowed_run_ids:
        return None
    return (
        f"checkpoint path {target} holds a checkpoint "
        f"(stop_reason={data.get('stop_reason')!s}) of another run "
        f"(run {run_id}); refusing to overwrite it. Resume or delete it, use another path, or pass "
        "overwrite_checkpoint=True to replace it."
    )


def claim_checkpoint(path: str | Path, loaded: dict[str, Any]) -> Path:
    """Take a checkpoint out of circulation before resuming it.

    The file is renamed to ``<name>.consumed-<UTC time>-<random>`` with
    ``os.replace``, which is atomic: when several resumes race, exactly
    one rename succeeds and the others get :class:`CheckpointError`, so
    pending tool calls run at most once. Each claim gets a new name, so
    an earlier consumed copy is never overwritten; they are kept as an
    audit trail. ``loaded`` is the content the caller read earlier; if
    the claimed file differs (it was rewritten in between), the claim is
    undone where possible and refused. Returns the consumed path.
    """
    path = Path(path)
    claimed = _new_consumed_path(path)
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


# -- ownership of in-progress checkpoints ----------------------------------

# Run ids of runs executing in this process right now.
_ACTIVE_RUNS: set[str] = set()


def new_owner() -> dict[str, Any]:
    """Identity of a run, recorded in every checkpoint it writes."""
    return {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "run_id": uuid.uuid4().hex,
    }


def owner_alive(owner: Any) -> bool | None:
    """Is the run that wrote a checkpoint still running?

    True or False when it can be told: the run is in this process (its
    run id is active or not), or in another process on this host (the
    pid exists or not; a reused pid reads as alive). None when it
    cannot: no owner recorded, another host, or Windows, where probing
    a pid with ``os.kill`` would terminate it.
    """
    if not isinstance(owner, dict) or owner.get("host") != socket.gethostname():
        return None
    pid = owner.get("pid")
    if not _is_int(pid) or pid <= 0:
        return None
    if pid == os.getpid():
        return owner.get("run_id") in _ACTIVE_RUNS
    if os.name == "nt":
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def check_checkpoint_path(path: str | Path) -> None:
    """Fail early (``ValueError``) when checkpoints cannot be written to
    ``path``: its nearest existing ancestor is not a writable directory,
    or ``path`` holds a file that is not a checkpoint, which the run
    would overwrite. A file that disappears while it is checked (another
    resume claimed it) counts as absent: the claim reports it."""
    target = Path(path)
    try:
        mode: int | None = target.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        mode = None  # absent; the directory check below still applies
    if mode is not None:
        if not stat.S_ISREG(mode):
            raise ValueError(f"checkpoint path {target} is not a file")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {"version": CHECKPOINT_VERSION}  # gone: nothing to overwrite
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            data = None
        if not (isinstance(data, dict) and data.get("version") == CHECKPOINT_VERSION):
            raise ValueError(
                f"checkpoint path {target} holds a file that is not a "
                "checkpoint; refusing to overwrite it"
            )
    parent = target.absolute().parent
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(
            f"checkpoint path {target} is not writable ({parent} is not a "
            "writable directory)"
        )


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
    "check_checkpoint_path",
    "consumed_copies",
    "load_checkpoint",
    "new_owner",
    "overwrite_refusal",
    "owner_alive",
    "set_aside_stale",
    "stale_copies",
    "validate_checkpoint",
    "write_checkpoint_file",
]
