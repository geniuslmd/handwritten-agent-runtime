"""Context policies: what the model sees on each call."""

from __future__ import annotations

import json
from typing import Protocol, runtime_checkable

from .messages import Message

# --------------------------------------------------------------------------
# Context management
# --------------------------------------------------------------------------


@runtime_checkable
class ContextPolicy(Protocol):
    """Hook that decides what the model sees before each model call.

    It receives a copy of the full history and returns the view for the
    next model call; the agent's history itself is never replaced.
    """

    def apply(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Return ``(messages_for_the_model, dropped_count)``."""
        ...


def estimate_tokens(messages: list[Message]) -> int:
    """Rough token estimate: total characters / 4.

    This is a heuristic for budgeting, not a real tokenizer — it exists so
    the policy has *some* stable, dependency-free size signal.
    """
    chars = 0
    for m in messages:
        chars += len(m.content)
        for call in m.tool_calls:
            chars += len(call.name) + len(json.dumps(call.arguments))
    return (chars + 3) // 4


class TokenBudgetContextPolicy:
    """Trim old history when the conversation exceeds an estimated budget.

    The result is always a well-formed conversation:

    - System messages and the first user message (the task) are pinned
      and never dropped.
    - The rest is kept as a *contiguous* most-recent tail: walking back
      from the newest message, older messages are kept until the next
      one does not fit, and everything before that point is dropped.
      (Skipping one large message to keep older ones would leave a gap
      the model cannot see.)
    - An assistant message that requested tool calls and the tool
      results answering it form one unit, kept or dropped together, so
      no call loses its result and no result is orphaned.
    - The newest unit is always kept, even when it alone exceeds the
      budget: the model must see the latest results to make progress.
      The budget is therefore a target, not a hard limit.

    The policy only shapes what the *model* sees for one call; the
    agent's own history is not modified (see :class:`Agent`).
    """

    def __init__(self, max_estimated_tokens: int = 4000) -> None:
        if max_estimated_tokens < 1:
            raise ValueError("max_estimated_tokens must be >= 1")
        self.max_estimated_tokens = max_estimated_tokens

    def apply(self, messages: list[Message]) -> tuple[list[Message], int]:
        if estimate_tokens(messages) <= self.max_estimated_tokens:
            return messages, 0
        pinned = {i for i, m in enumerate(messages) if m.role == "system"}
        first_user = next(
            (i for i, m in enumerate(messages) if m.role == "user"), None
        )
        if first_user is not None:
            pinned.add(first_user)

        # Group the unpinned messages into units: an assistant message
        # plus the tool results that follow it, or a single message.
        units: list[list[int]] = []
        for i, m in enumerate(messages):
            if i in pinned:
                continue
            if (
                m.role == "tool"
                and units
                and messages[units[-1][0]].role == "assistant"
                and messages[units[-1][0]].tool_calls
            ):
                units[-1].append(i)
            else:
                units.append([i])

        def cost(indices: list[int]) -> int:
            return estimate_tokens([messages[i] for i in indices])

        budget_left = self.max_estimated_tokens - cost(sorted(pinned))
        kept = set(pinned)
        for n, unit in enumerate(reversed(units)):
            unit_cost = cost(unit)
            if n > 0 and unit_cost > budget_left:
                break  # contiguous tail: stop at the first misfit
            kept.update(unit)
            budget_left -= unit_cost
        result = [m for i, m in enumerate(messages) if i in kept]
        return result, len(messages) - len(result)


__all__ = ["ContextPolicy", "TokenBudgetContextPolicy", "estimate_tokens"]
