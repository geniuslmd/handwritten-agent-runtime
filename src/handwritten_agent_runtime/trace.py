"""Trace spans and streaming run events."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .runtime import RunResult

# --------------------------------------------------------------------------
# Trace + events
# --------------------------------------------------------------------------


@dataclass
class TraceEvent:
    kind: str  # model_call | model_retry | tool_call | tool_result |
    #            tool_error | context_trimmed | approval |
    #            output_validation | grounding_check | stop
    detail: str
    data: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    name: str = ""
    duration_ms: Optional[float] = None
    status: str = "ok"  # ok | error

    def __str__(self) -> str:
        return f"[{self.kind}] {self.detail}"

    def to_span(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "name": self.name,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "detail": self.detail,
            "data": self.data,
        }

    @classmethod
    def from_span(cls, span: dict[str, Any]) -> "TraceEvent":
        """Inverse of :meth:`to_span` (used when loading a checkpoint)."""
        return cls(
            kind=span["kind"],
            detail=span.get("detail", ""),
            data=span.get("data", {}),
            step=span.get("step", 0),
            name=span.get("name", ""),
            duration_ms=span.get("duration_ms"),
            status=span.get("status", "ok"),
        )


def trace_to_json(trace: list[TraceEvent], indent: int = 2) -> str:
    """Serialize a trace to JSON spans (step, kind, name, duration, status)."""
    return json.dumps([e.to_span() for e in trace], ensure_ascii=False, indent=indent)


@dataclass
class RunEvent:
    """One event from the streaming run API.

    ``kind`` is one of: run_started, context_trimmed, model_responded,
    model_retry, approval_requested, approval_denied, approval_pending,
    output_validation_failed, grounding_checked, tool_started,
    tool_finished, tool_failed, run_stopped. The final event
    (``run_stopped``) carries the completed :class:`RunResult` in
    ``result``.
    """

    kind: str
    step: int = 0
    name: str = ""
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: Optional[float] = None
    result: Optional["RunResult"] = None


def format_trace(trace: list[TraceEvent]) -> str:
    """Render a trace as plain text for the CLI demo."""
    return "\n".join(str(event) for event in trace)


__all__ = ["RunEvent", "TraceEvent", "format_trace", "trace_to_json"]
