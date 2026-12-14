"""Tools and the tool registry: specs from type hints, argument checks."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Optional, get_type_hints

# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

_TYPE_MAP: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python type hint to a small JSON-schema-style fragment."""
    if annotation in _TYPE_MAP:
        return {"type": _TYPE_MAP[annotation]}
    origin = getattr(annotation, "__origin__", None)
    if origin is list:
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    args = [a for a in getattr(annotation, "__args__", ()) if a is not type(None)]
    if len(args) == 1 and args[0] in _TYPE_MAP:
        return {"type": _TYPE_MAP[args[0]]}
    return {"type": "string"}


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


@dataclass
class Tool:
    """A registered tool: callable plus its spec.

    ``approval_required`` tools are not executed until the agent's
    approval callback consents (see :class:`Agent`). ``timeout_s``
    overrides the agent's default ``tool_timeout_s`` for this tool.

    A tool function may return either a plain value (serialized as the
    tool result) or a dict of exactly ``{"content": ..., "trace_data":
    {...}}`` — then ``content`` becomes the result and ``trace_data`` is
    merged into the tool's trace span. Sub-agent delegation uses this to
    report the child's step count without polluting the result text.
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON-schema-style object schema
    func: Callable[..., Any]
    approval_required: bool = False
    read_only: bool = False
    timeout_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.timeout_s is not None and not self.timeout_s > 0:
            raise ValueError("timeout_s must be > 0 (or None for the default)")

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "read_only": self.read_only,
            "approval_required": self.approval_required,
        }

    def validate(self, arguments: dict[str, Any]) -> Optional[str]:
        """Return an error string, or None if the arguments are acceptable."""
        if not isinstance(arguments, dict):
            return "arguments must be a JSON object"
        props: dict[str, Any] = self.parameters.get("properties", {})
        for required in self.parameters.get("required", []):
            if required not in arguments:
                return f"missing required argument: {required}"
        for key, value in arguments.items():
            if key not in props:
                return f"unknown argument: {key}"
            expected = props[key].get("type")
            if expected and not _type_matches(value, expected):
                return (
                    f"argument {key!r} must be of type {expected}, "
                    f"got {type(value).__name__}"
                )
        return None


class ToolRegistry:
    """Holds tools; use :meth:`tool` as a decorator to register functions.

    Names are unique: registering a second tool under an existing name
    raises ``ValueError`` instead of silently replacing the first one.
    Silent replacement would let a later source of tools (an MCP
    server, say) swap out a jailed or approval-gated local tool for its
    own implementation without anyone noticing.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(
        self,
        func: Optional[Callable[..., Any]] = None,
        *,
        approval_required: bool = False,
        read_only: bool = False,
        timeout_s: Optional[float] = None,
    ) -> Callable[..., Any]:
        """Register a function as a tool.

        Usable bare (``@registry.tool``) or with options
        (``@registry.tool(approval_required=True)``). The JSON-schema-style
        spec is generated from the function's type hints and docstring.
        ``read_only`` marks tools that never mutate anything (a
        read/write separation hint for callers and policies; it also
        decides whether a timed-out call may be retried, see
        :class:`Agent`). ``timeout_s`` overrides the agent's default
        tool timeout for this tool.
        """

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            name = f.__name__
            doc = inspect.getdoc(f) or ""
            description = doc.strip().split("\n")[0] if doc.strip() else name
            signature = inspect.signature(f)
            try:
                hints = get_type_hints(f)
            except Exception:
                hints = {}
            properties: dict[str, Any] = {}
            required: list[str] = []
            for param_name, param in signature.parameters.items():
                if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue
                properties[param_name] = _annotation_to_schema(
                    hints.get(param_name, param.annotation)
                )
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
            parameters: dict[str, Any] = {
                "type": "object",
                "properties": properties,
            }
            if required:
                parameters["required"] = required
            self.register_tool(
                Tool(
                    name=name,
                    description=description,
                    parameters=parameters,
                    func=f,
                    approval_required=approval_required,
                    read_only=read_only,
                    timeout_s=timeout_s,
                )
            )
            return f

        if func is not None:
            return register(func)
        return register

    def register_tool(self, tool: Tool) -> Tool:
        """Register an already-built Tool (used by the MCP bridge).

        Raises ``ValueError`` if a tool with the same name exists.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"tool {tool.name!r} is already registered; refusing to "
                "replace it"
            )
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [self._tools[name].spec() for name in self.names()]


__all__ = ["Tool", "ToolRegistry"]
