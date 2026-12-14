"""Hand-rolled JSON-schema-lite validation for structured output.

Standard library only, deliberately small. A schema is a plain dict in a
subset of JSON Schema:

- ``type``: "string" | "integer" | "number" | "boolean" | "array" |
  "object" | "null"
- ``required``: list of property names an object must have
- ``properties``: per-property subschemas (objects)
- ``items``: subschema applied to every element (arrays)
- ``enum``: list of allowed values
- ``enum_from``: name of a *dynamic* enum binding — the allowed values
  are not written in the schema but computed from the current run
  (e.g. the rail lines a tool actually returned). Resolve bindings
  with :func:`resolve_enum_bindings` before validating; a schema that
  still contains ``enum_from`` at validation time is a configuration
  error and fails validation with an explicit message.
- ``minimum`` / ``maximum``: numeric bounds (inclusive)
- ``minLength`` / ``maxLength``: string length bounds (inclusive)

:func:`validate_value` returns a list of human-readable error strings
(empty when valid). :func:`validate_output` first parses a model's final
answer as JSON, then validates it — a non-JSON answer is one error, not
an exception. Booleans are *not* integers here (``True`` fails an
``integer`` check), matching JSON Schema semantics rather than Python's.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable
from typing import Any

# An enum binding extractor: given the run's tool-result texts, return
# the values a field is allowed to take in this run.
EnumExtractor = Callable[[list[str]], Iterable[Any]]


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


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
    if expected == "null":
        return value is None
    return True  # unknown type names are ignored, not errors


def validate_value(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate ``value`` against a schema-lite dict; return error strings."""
    errors: list[str] = []

    if "enum_from" in schema:
        errors.append(
            f"{path}: dynamic enum binding {schema['enum_from']!r} was "
            "not resolved before validation (see resolve_enum_bindings)"
        )
        return errors

    if (
        isinstance(schema.get("enum"), list)
        and value not in schema["enum"]
    ):
        errors.append(f"{path}: {value!r} is not one of {schema['enum']!r}")

    expected = schema.get("type")
    if expected is not None and not _type_matches(value, expected):
        errors.append(
            f"{path}: expected type {expected}, got {_type_name(value)}"
        )
        return errors  # deeper checks would only add noise

    # Bounds are only applied when they are themselves well-typed;
    # a malformed bound is ignored rather than crashing the check.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if (
            isinstance(minimum, (int, float))
            and not isinstance(minimum, bool)
            and value < minimum
        ):
            errors.append(
                f"{path}: {value} is less than the minimum of {minimum}"
            )
        maximum = schema.get("maximum")
        if (
            isinstance(maximum, (int, float))
            and not isinstance(maximum, bool)
            and value > maximum
        ):
            errors.append(
                f"{path}: {value} is greater than the maximum of {maximum}"
            )

    if isinstance(value, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(value) < min_length:
            errors.append(
                f"{path}: string of length {len(value)} is shorter than "
                f"minLength {min_length}"
            )
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(value) > max_length:
            errors.append(
                f"{path}: string of length {len(value)} is longer than "
                f"maxLength {max_length}"
            )

    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required property {name!r}")
        properties = schema.get("properties", {})
        for key, subschema in properties.items():
            if key in value and isinstance(subschema, dict):
                errors.extend(
                    validate_value(value[key], subschema, f"{path}.{key}")
                )

    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                errors.extend(validate_value(item, item_schema, f"{path}[{i}]"))

    return errors


def resolve_enum_bindings(
    schema: dict[str, Any],
    bindings: dict[str, EnumExtractor],
    corpus_texts: Iterable[str],
) -> dict[str, Any]:
    """Return a copy of ``schema`` with every ``enum_from`` resolved.

    Each ``{"enum_from": name}`` node loses that key and gains
    ``{"enum": [...]}`` whose values are ``bindings[name]`` applied to
    the run's tool-result texts (de-duplicated, order preserved). Other
    keys of the node (``type`` etc.) are kept. Raises ``ValueError``
    for a binding name with no extractor — a configuration error the
    caller should see loudly, not a validation failure.
    """
    corpus = list(corpus_texts)
    resolved_cache: dict[str, list[Any]] = {}

    def values_for(name: str) -> list[Any]:
        if name not in bindings:
            raise ValueError(f"unknown enum binding: {name!r}")
        if name not in resolved_cache:
            values: list[Any] = []
            for value in bindings[name](corpus):
                if value not in values:
                    values.append(value)
            resolved_cache[name] = values
        return resolved_cache[name]

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for key, sub in node.items():
                if key == "enum_from":
                    out["enum"] = values_for(str(sub))
                else:
                    out[key] = walk(sub)
            return out
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(copy.deepcopy(schema))


def validate_output(text: str, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """Parse ``text`` as JSON and validate it against ``schema``.

    Returns ``(parsed, [])`` on success and ``(None, errors)`` on any
    failure — including the answer not being JSON at all.
    """
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, [f"answer is not valid JSON: {exc}"]
    errors = validate_value(parsed, schema)
    if errors:
        return None, errors
    return parsed, []


__all__ = [
    "EnumExtractor",
    "resolve_enum_bindings",
    "validate_output",
    "validate_value",
]
