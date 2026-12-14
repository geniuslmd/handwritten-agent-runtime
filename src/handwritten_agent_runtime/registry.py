"""Tools and the tool registry: specs from type hints, argument checks."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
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


_KNOWN_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "array", "object", "null"}
)


def _type_matches(value: Any, expected: Any) -> bool:
    """JSON-schema ``type`` check; a list of types is a union."""
    if isinstance(expected, list):
        return any(_type_matches(value, t) for t in expected)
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
    if expected == "null":
        return value is None
    return True  # a type name outside JSON Schema's core set: not checked


def _keyword_names(func: Callable[..., Any]) -> Optional[frozenset[str]]:
    """Names ``func`` accepts as keywords, or None if it accepts any."""
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return None  # no introspectable signature: let the call decide
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return frozenset(
        p.name
        for p in params
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def _check_subschema(where: str, schema: Any) -> None:
    if isinstance(schema, bool):
        return  # true = any value, false = no value
    if not isinstance(schema, dict):
        raise ValueError(
            f"{where} must be an object or a boolean, got {type(schema).__name__}"
        )
    expected = schema.get("type")
    if expected is None or isinstance(expected, str):
        return
    if isinstance(expected, list) and all(isinstance(t, str) for t in expected):
        return
    raise ValueError(f"{where}: 'type' must be a string or a list of strings")


def check_parameters_schema(schema: Any) -> None:
    """Raise ``ValueError`` unless ``schema`` has the shape the argument
    check relies on.

    Accepted: an object schema (``"type"`` absent or ``"object"``) whose
    ``properties`` maps names to object or boolean subschemas, whose
    ``required`` is a list of strings, and whose ``additionalProperties``
    is a boolean or an object subschema. Each subschema's ``type`` may
    be a string or a list of strings. Other keywords are allowed and
    ignored: the argument check enforces ``required``, property
    ``type`` and ``additionalProperties``, nothing more (no ``enum``,
    ranges, patterns or nested object checks).
    """
    if not isinstance(schema, dict):
        raise ValueError(
            f"parameters schema must be an object, got {type(schema).__name__}"
        )
    if schema.get("type", "object") != "object":
        raise ValueError("parameters schema must have type 'object'")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("'properties' must be an object")
    for name, sub in properties.items():
        _check_subschema(f"property {name!r}", sub)
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(r, str) for r in required
    ):
        raise ValueError("'required' must be a list of strings")
    _check_subschema("'additionalProperties'", schema.get("additionalProperties", True))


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
    _keyword_names: Optional[frozenset[str]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.timeout_s is not None and not self.timeout_s > 0:
            raise ValueError("timeout_s must be > 0 (or None for the default)")
        check_parameters_schema(self.parameters)
        self._keyword_names = _keyword_names(self.func)

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "read_only": self.read_only,
            "approval_required": self.approval_required,
        }

    def validate(self, arguments: dict[str, Any]) -> Optional[str]:
        """Return an error string, or None if the arguments are acceptable.

        Enforces ``required``, each property's ``type`` (unions
        included), boolean subschemas and ``additionalProperties``
        (absent means allowed, as in JSON Schema). An argument the
        function itself cannot accept (no such parameter and no
        ``**kwargs``) is rejected here too, before any call. See
        :func:`check_parameters_schema` for what is not checked.
        """
        if not isinstance(arguments, dict):
            return "arguments must be a JSON object"
        props: dict[str, Any] = self.parameters.get("properties", {})
        extra: Any = self.parameters.get("additionalProperties", True)
        for required in self.parameters.get("required", []):
            if required not in arguments:
                return f"missing required argument: {required}"
        for key, value in arguments.items():
            if key in props:
                sub = props[key]
                if sub is False:
                    return f"argument {key!r} is not allowed"
            else:
                sub = extra
                if sub is False or (
                    self._keyword_names is not None
                    and key not in self._keyword_names
                ):
                    return f"unknown argument: {key}"
            expected = sub.get("type") if isinstance(sub, dict) else None
            if expected and not _type_matches(value, expected):
                return (
                    f"argument {key!r} must be of type "
                    f"{' or '.join(expected) if isinstance(expected, list) else expected}, "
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


__all__ = ["Tool", "ToolRegistry", "check_parameters_schema"]
