"""The three bundled tools: calculator, unit_convert, kb_search.

All three are offline and deterministic. They are registered on a
:class:`~handwritten_agent_runtime.runtime.ToolRegistry` via :func:`build_registry`.

Note on the calculator: many tutorials implement it with a bare ``eval()``.
This one deliberately does not — it walks the parsed AST and only allows a
whitelist of operators, functions and constants, so strings like
``__import__('os')`` are rejected structurally, not by string filtering.
"""

from __future__ import annotations

import ast
import math
import re

from .runtime import ToolRegistry

# --------------------------------------------------------------------------
# calculator — safe AST evaluator
# --------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "floor": math.floor,
    "ceil": math.ceil,
    "abs": abs,
}

_CONSTANTS = {"pi": math.pi, "e": math.e}

MAX_EXPONENT = 1000

# A numeric literal glued to a following name ("1if", "12in", "0x1for").
# Python's parser accepts some of these with a SyntaxWarning ("invalid
# decimal literal") and rejects others; either way they are never a
# valid calculator expression, so they are refused before parsing —
# which also keeps model-supplied garbage from printing warnings. The
# scan tokenizes left to right like Python does (numbers, names, any
# other character), so "1e5", "0x1f" and "log10" are single tokens.
_LEX_RE = re.compile(
    r"(?P<num>0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+"
    r"|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?)"
    r"|(?P<name>[^\W\d]\w*)"
    r"|.",
    re.DOTALL,
)


def _glued_literal(expression: str) -> str | None:
    """The first number token directly followed by a name, if any."""
    previous: re.Match[str] | None = None
    for token in _LEX_RE.finditer(expression):
        if (
            token.lastgroup == "name"
            and previous is not None
            and previous.lastgroup == "num"
        ):
            return previous.group(0) + token.group(0)
        previous = token
    return None


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"only numeric literals are allowed, got {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ValueError(f"operator not allowed: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Pow and abs(right) > MAX_EXPONENT:
            raise ValueError(
                f"exponent too large: |{right}| > {MAX_EXPONENT}"
            )
        return float(_BIN_OPS[op_type](left, right))
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"unary operator not allowed: {op_type.__name__}")
        return float(_UNARY_OPS[op_type](_eval_node(node.operand)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct calls to whitelisted functions are allowed")
        name = node.func.id
        if name not in _FUNCTIONS:
            raise ValueError(f"function not allowed: {name!r}")
        if node.keywords:
            raise ValueError("keyword arguments are not allowed")
        args = [_eval_node(arg) for arg in node.args]
        return float(_FUNCTIONS[name](*args))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return float(_CONSTANTS[node.id])
        raise ValueError(f"name not allowed: {node.id!r}")
    raise ValueError(f"syntax not allowed: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression safely (+ - * / // % **, parentheses, sqrt/log/sin/cos/floor/ceil, pi/e)."""
    glued = _glued_literal(expression)
    if glued is not None:
        raise ValueError(
            f"could not parse expression: {glued[:40]!r} is a number "
            "directly followed by a name"
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"could not parse expression: {exc.msg}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ValueError("expression is too deeply nested") from exc
    try:
        result = _eval_node(tree)
    except RecursionError as exc:
        raise ValueError("expression is too deeply nested") from exc
    # ArithmeticError subclasses (ZeroDivisionError, OverflowError)
    # and ValueError from the whitelist propagate unchanged: they are
    # this tool's documented error channels, not crashes.
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("result is not a finite number")
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return repr(result)


# --------------------------------------------------------------------------
# unit_convert
# --------------------------------------------------------------------------

# factor = how many base units one unit is worth (base: metre / gram)
_LENGTH = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "inch": 0.0254,
    "ft": 0.3048,
    "mi": 1609.344,
}

_WEIGHT = {
    "g": 1.0,
    "kg": 1000.0,
    "oz": 28.349523125,
    "lb": 453.59237,
}

_TEMPERATURE_UNITS = {"C", "F", "K"}


def _to_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15  # K


def _from_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15  # K


def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between units of length (m/km/mi/ft/inch/cm/mm), weight (kg/g/lb/oz) or temperature (C/F/K)."""
    if from_unit in _TEMPERATURE_UNITS or to_unit in _TEMPERATURE_UNITS:
        if from_unit not in _TEMPERATURE_UNITS or to_unit not in _TEMPERATURE_UNITS:
            raise ValueError(
                f"cannot convert between {from_unit!r} and {to_unit!r}: different dimensions"
            )
        result = _from_celsius(_to_celsius(float(value), from_unit), to_unit)
    else:
        table = None
        for candidate in (_LENGTH, _WEIGHT):
            if from_unit in candidate and to_unit in candidate:
                table = candidate
                break
        if table is None:
            raise ValueError(
                f"unsupported conversion: {from_unit!r} -> {to_unit!r}. "
                "Length: m/km/mi/ft/inch/cm/mm; weight: kg/g/lb/oz; temperature: C/F/K."
            )
        result = float(value) * table[from_unit] / table[to_unit]
    if result == int(result):
        rendered = str(int(result))
    else:
        rendered = f"{result:.6g}"
    return f"{value} {from_unit} = {rendered} {to_unit}"


# --------------------------------------------------------------------------
# kb_search — tiny bundled knowledge base (original documents)
# --------------------------------------------------------------------------

DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "agent-loop",
        "title": "The agent loop",
        "text": (
            "An agent loop repeats three steps: the model reads the "
            "conversation, it either answers or requests tool calls, and the "
            "runtime executes those calls and feeds the results back as tool "
            "messages. The loop ends when the model produces a plain text "
            "answer or when a step budget runs out. Keeping the loop small "
            "and explicit makes every decision auditable afterwards."
        ),
    },
    {
        "id": "tool-calling",
        "title": "Tool calling basics",
        "text": (
            "In tool calling, the model never runs code itself. It emits a "
            "structured request with a tool name and JSON arguments. The "
            "runtime validates the arguments against the tool's schema, "
            "executes the function, and returns the output as a tool "
            "message. Validation matters because models regularly produce "
            "missing fields or wrong types."
        ),
    },
    {
        "id": "tool-safety",
        "title": "Making tools safe to fail",
        "text": (
            "Tools should be safe to fail. A timeout, an exception, or "
            "invalid arguments should come back to the model as an error "
            "message it can react to, not as a crash that kills the whole "
            "run. Degrading gracefully — answering without the failed tool "
            "or trying a different one — is what separates a demo from a "
            "runtime you can leave running."
        ),
    },
    {
        "id": "tokyo-travel",
        "title": "Notes on travelling in Tokyo",
        "text": (
            "Tokyo's rail network has dozens of operators, and the Yamanote "
            "loop line ties the major hubs together: Shinjuku, Ikebukuro, "
            "Ueno, Tokyo and Shinagawa. A rechargeable IC card works on "
            "almost every train and bus in the city. For a day trip, "
            "grouping sights by neighbourhood beats crossing the city "
            "twice, because even fast trains make cross-town hops cost "
            "twenty minutes or more."
        ),
    },
    {
        "id": "rag-basics",
        "title": "Retrieval-augmented generation in brief",
        "text": (
            "Retrieval-augmented generation, or RAG, grounds a language "
            "model in documents it did not memorise. Documents are split "
            "into chunks, embedded into vectors, and stored in an index. "
            "At question time the system retrieves the most similar chunks "
            "and places them in the prompt, so the answer can cite real "
            "sources instead of improvising. Retrieval quality, not model "
            "size, is usually the bottleneck."
        ),
    },
    {
        "id": "embeddings",
        "title": "Embeddings and similarity",
        "text": (
            "An embedding maps text to a vector of numbers so that similar "
            "meanings end up close together. Cosine similarity is the usual "
            "way to measure that closeness. Multilingual embedding models "
            "place translations near each other, which lets a question in "
            "one language retrieve documents written in another — useful, "
            "and worth verifying with a small evaluation set before "
            "trusting it."
        ),
    },
    {
        "id": "stop-conditions",
        "title": "Why agents need stop conditions",
        "text": (
            "A model that keeps requesting tools forever will happily burn "
            "an entire budget doing it. A runtime therefore needs explicit "
            "stop conditions: a final answer, a maximum number of steps, "
            "sometimes a cost or time ceiling. Hitting the limit should be "
            "a normal, reportable outcome of the run — a stopped state the "
            "caller can inspect — not an exception."
        ),
    },
    {
        "id": "safe-calculator",
        "title": "Why calculators should not use eval",
        "text": (
            "Giving a language model a calculator tool implemented with "
            "eval means giving it arbitrary code execution. A safer design "
            "parses the expression into a syntax tree and evaluates only "
            "whitelisted operators, functions and constants. Anything else "
            "— attribute access, imports, unknown names — is rejected by "
            "construction, which is much stronger than filtering strings."
        ),
    },
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def kb_search(query: str, top_k: int = 3) -> str:
    """Search the bundled knowledge base (agent loops, tool calling, Tokyo travel, RAG) by keyword overlap."""
    query_tokens = set(_tokens(query))
    if not query_tokens:
        raise ValueError("query contains no searchable tokens")
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in DOCUMENTS:
        doc_tokens = _tokens(doc["title"] + " " + doc["text"])
        score = sum(doc_tokens.count(tok) for tok in query_tokens)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    if not scored:
        return "no matching documents"
    lines = []
    for score, doc in scored[: max(1, int(top_k))]:
        text = doc["text"]
        snippet = text[:160] + ("..." if len(text) > 160 else "")
        lines.append(f"[{doc['id']}] {doc['title']} (score {score}): {snippet}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.tool(calculator)
    registry.tool(unit_convert)
    registry.tool(kb_search)
    return registry


__all__ = ["DOCUMENTS", "build_registry", "calculator", "kb_search", "unit_convert"]
