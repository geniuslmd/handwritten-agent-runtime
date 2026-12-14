"""Conversation messages, tool calls and the model protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------

ROLES = ("system", "user", "assistant", "tool")


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """A single conversation message.

    ``role == "tool"`` messages carry the result of a ToolCall back to the
    model; ``tool_call_id`` links them. ``is_error`` marks results that are
    actually failures (validation, exception, timeout, denial) so callers
    and models can tell them apart from successful output.
    """

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    is_error: bool = False

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "name": c.name, "arguments": c.arguments}
                for c in self.tool_calls
            ]
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.is_error:
            d["is_error"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        """Inverse of :meth:`to_dict` (used when loading a checkpoint)."""
        calls = [
            ToolCall(
                id=c["id"],
                name=c["name"],
                arguments=c.get("arguments", {}),
            )
            for c in data.get("tool_calls", [])
        ]
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            is_error=bool(data.get("is_error", False)),
        )


# --------------------------------------------------------------------------
# Model protocol
# --------------------------------------------------------------------------


@dataclass
class ModelResponse:
    """What a model returns from one completion."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class Model(Protocol):
    """Anything that can complete a conversation, optionally calling tools."""

    def complete(
        self, messages: list[Message], tool_specs: list[dict[str, Any]]
    ) -> ModelResponse:
        ...


__all__ = ["ROLES", "Message", "Model", "ModelResponse", "ToolCall"]
