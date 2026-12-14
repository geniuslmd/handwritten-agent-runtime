"""The quickstart in both READMEs is real code: run it and check the
output its comments promise. Both READMEs must carry the same code."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _quickstart(readme: str) -> str:
    text = (ROOT / readme).read_text(encoding="utf-8")
    match = re.search(r"<!-- quickstart -->\s*```python\n(.*?)```", text, re.S)
    assert match, f"{readme} has no quickstart block"
    return match.group(1)


def test_both_readmes_carry_the_same_quickstart():
    assert _quickstart("README.md") == _quickstart("README.ja.md")


@pytest.mark.parametrize("readme", ["README.md", "README.ja.md"])
def test_quickstart_runs_and_prints_what_it_says(readme):
    code = _quickstart(readme)
    assert len(code.strip().splitlines()) <= 20
    expected = [
        line.split("# ", 1)[1].strip()
        for line in code.splitlines()
        if line.startswith("print(") and "# " in line
    ]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, readme, "exec"), {"__name__": "quickstart"})
    assert out.getvalue().splitlines() == expected


def _outline(readme: str) -> tuple[int, int, int, list[str]]:
    text = (ROOT / readme).read_text(encoding="utf-8")
    headings = len(re.findall(r"^#{2,3} ", text, re.M))
    blocks = len(re.findall(r"^```", text, re.M))
    table_rows = len(re.findall(r"^\|", text, re.M))
    tests = sorted(set(re.findall(r"tests/test_\w+\.py", text)))
    return headings, blocks, table_rows, tests


def test_japanese_readme_mirrors_the_english_one():
    """Same sections, code blocks, table rows and test references."""
    assert _outline("README.ja.md") == _outline("README.md")
