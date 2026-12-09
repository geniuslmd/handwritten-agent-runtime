"""Example application: a file-research agent over a jailed workspace.

The agent gets the four workspace sandbox tools (list_dir, read_file,
write_file, search_files) jailed to a small fixture workspace that
this script creates — a fictional project's notes. The fixed question
cannot be answered from any single file: the agent must search for
the budget, read the file that states it, search for the public-beta
milestone, and read the roadmap.

Default run is the deterministic ScriptedModel demo (the same flow the
tests exercise). `--ollama` runs the same question against a local
Ollama model instead, with whatever outcome actually happens.

Usage:
    .venv/bin/python examples/file_research.py            # scripted demo
    .venv/bin/python examples/file_research.py --ollama   # live model
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import OllamaModel, ScriptedModel  # noqa: E402
from src.runtime import Agent, RunResult, format_trace  # noqa: E402
from src.workspace_tools import build_workspace_registry  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent / "fixture_workspace"

FIXTURE_FILES = {
    "README.md": (
        "# Project Ares\n\n"
        "A small internal tool for tracking lab equipment bookings.\n"
        "See docs/roadmap.md for milestones and docs/budget.txt for\n"
        "the approved budget.\n"
    ),
    "docs/budget.txt": (
        "Project Ares - approved budget\n"
        "hardware: 1800 USD\n"
        "software licenses: 900 USD\n"
        "contractor: 1500 USD\n"
        "Total budget: 4200 USD\n"
    ),
    "docs/roadmap.md": (
        "# Roadmap\n\n"
        "- M1 (2026-11): internal alpha, team only\n"
        "- M2 (2027-01): public beta, open to partner labs\n"
        "- M3 (2027-04): general availability\n"
    ),
    "notes/meeting-2026-12-01.md": (
        "# Meeting notes 2026-12-01\n\n"
        "The beta scope was trimmed: no mobile app in M2. The budget\n"
        "was approved as written in docs/budget.txt. Next review in\n"
        "January.\n"
    ),
}

QUESTION = (
    "Research this workspace and answer two things: "
    "(1) Which document states the total budget for Project Ares, and "
    "what is the total budget? "
    "(2) Which milestone is the public beta? "
    "Use search_files to find the relevant documents and read_file to "
    "read them before answering."
)

SYSTEM_PROMPT = (
    "You are a research assistant with file tools jailed to a small "
    "workspace. Search before you read, read before you answer, and "
    "only state facts the files actually contain."
)

SCRIPT = [
    {"tool_calls": [{"name": "search_files", "arguments": {"query": "Total budget"}}]},
    {"tool_calls": [{"name": "read_file", "arguments": {"path": "docs/budget.txt"}}]},
    {"tool_calls": [{"name": "search_files", "arguments": {"query": "public beta"}}]},
    {"tool_calls": [{"name": "read_file", "arguments": {"path": "docs/roadmap.md"}}]},
    "The total budget is stated in docs/budget.txt: 4200 USD. "
    "The public beta is milestone M2 (2027-01).",
]


def create_fixture_workspace(root: Path) -> Path:
    """(Re)create the fixture workspace under ``root``."""
    if root.exists():
        shutil.rmtree(root)
    for relative, content in FIXTURE_FILES.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def run_demo(model, root: Path) -> RunResult:
    registry = build_workspace_registry(root)
    agent = Agent(model=model, registry=registry, max_steps=10)
    return agent.run(QUESTION, system_prompt=SYSTEM_PROMPT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="run against a local Ollama server instead of the scripted demo",
    )
    args = parser.parse_args(argv)
    root = create_fixture_workspace(FIXTURE_DIR)
    print(f"fixture workspace: {root}")
    if args.ollama:
        model = OllamaModel(model="qwen2.5:3b-instruct")
    else:
        model = ScriptedModel(list(SCRIPT))
    result = run_demo(model, root)
    print(format_trace(result.trace))
    print(f"\nstop_reason: {result.stop_reason}")
    print(f"answer: {result.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
