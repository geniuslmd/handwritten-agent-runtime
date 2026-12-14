"""The runtime's selling point, checked: the package imports nothing
outside the Python standard library."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import handwritten_agent_runtime


def test_package_imports_only_the_standard_library():
    root = Path(handwritten_agent_runtime.__file__).parent
    modules = sorted(root.rglob("*.py"))  # subpackages too
    assert len(modules) >= 20
    assert any(p.parent.name == "harness" for p in modules)
    offenders = []
    for path in modules:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue  # relative imports stay inside the package
            for name in names:
                top = name.split(".")[0]
                if top != "__future__" and top not in sys.stdlib_module_names:
                    offenders.append(f"{path.relative_to(root)}: import {name}")
    assert offenders == []
