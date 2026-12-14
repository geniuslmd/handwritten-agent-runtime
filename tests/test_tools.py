"""Tests for the three bundled tools, including calculator safety."""

from __future__ import annotations

import pytest

from handwritten_agent_runtime.tools import calculator, kb_search, unit_convert


# calculator: happy paths ---------------------------------------------------


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("10 // 3", "3"),
        ("10 % 3", "1"),
        ("2 ** 10", "1024"),
        ("-5 + 3", "-2"),
        ("sqrt(16)", "4"),
        ("floor(2.7)", "2"),
        ("ceil(2.1)", "3"),
        ("pi", "3.141592653589793"),
    ],
)
def test_calculator_arithmetic(expression, expected):
    assert calculator(expression) == expected


def test_calculator_float_result():
    assert calculator("1 / 4") == "0.25"


# (8) calculator safety -------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "os.getcwd()",
        "x + 1",
        "[1, 2, 3][0]",
        "lambda: 1",
        "1 if True else 2",
    ],
)
def test_calculator_rejects_unsafe_input(expression):
    with pytest.raises(ValueError):
        calculator(expression)


def test_calculator_rejects_absurd_exponent():
    with pytest.raises(ValueError, match="exponent too large"):
        calculator("2**99999")
    with pytest.raises(ValueError, match="exponent too large"):
        calculator("2**1001")
    # the boundary itself is still allowed
    assert calculator("2**10") == "1024"


def test_calculator_rejects_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        calculator("1 / 0")


# unit_convert ------------------------------------------------------------------


def test_unit_convert_length():
    assert unit_convert(1, "km", "m") == "1 km = 1000 m"
    assert unit_convert(1, "mi", "km") == "1 mi = 1.60934 km"
    assert unit_convert(12, "inch", "cm") == "12 inch = 30.48 cm"


def test_unit_convert_weight():
    assert unit_convert(1, "kg", "g") == "1 kg = 1000 g"
    assert unit_convert(1, "lb", "kg") == "1 lb = 0.453592 kg"


def test_unit_convert_temperature():
    assert unit_convert(100, "C", "F") == "100 C = 212 F"
    assert unit_convert(0, "C", "K") == "0 C = 273.15 K"
    assert unit_convert(32, "F", "C") == "32 F = 0 C"


def test_unit_convert_rejects_cross_dimension():
    with pytest.raises(ValueError):
        unit_convert(1, "km", "kg")
    with pytest.raises(ValueError):
        unit_convert(1, "C", "m")
    with pytest.raises(ValueError):
        unit_convert(1, "km", "furlong")


# kb_search ---------------------------------------------------------------------


def test_kb_search_finds_relevant_doc():
    out = kb_search("how does the agent loop end")
    assert "[agent-loop]" in out or "[stop-conditions]" in out


def test_kb_search_tokyo():
    out = kb_search("tokyo rail yamanote")
    assert out.startswith("[tokyo-travel]")


def test_kb_search_no_match():
    assert kb_search("zzzqqq nonexistent") == "no matching documents"


def test_kb_search_respects_top_k():
    out = kb_search("model tool", top_k=1)
    assert out.count("\n") == 0
    assert out.startswith("[")
