"""Example application: a Tokyo travel agent built on the runtime.

The agent's tools come entirely from another project's two MCP
servers (langgraph-mcp-travel-agent), connected through this
runtime's hand-written MCP client bridge (JSON-RPC over stdio, no MCP
SDK on this side):

- travel-live  (src/live_server.py):  get_weather, plan_walk
- travel-local (src/local_server.py): search_spots, station_lines,
  find_rail_route, estimate_budget

The fixed question asks for four things: the weather in Tokyo, the
lines serving Shinjuku, the rail route Shinjuku -> Asakusa, and a
budget estimate for two people. Whatever the model actually does —
including tool errors, e.g. the weather API rate-limiting the shared
egress IP — is printed verbatim; nothing is dressed up.

The main run uses the runtime's grounding check in "retry" mode
(``handwritten_agent_runtime/grounding.py`` with the rail-line
vocabulary plugin ``grounding_rail.py``): the final summary's verifiable claims
(rail-line names, fares, minutes, distances) are checked against the
tool results, and any claim that appears nowhere in them is fed back
for one rewrite. A first version of this example let a summary ship
with an invented rail line in it; the grounding block printed at the
end shows what the check found this time.

The main run also carries a *coverage* requirement: the line names
the station_lines tool returned are the required points, so a
summary that quietly drops lines (which is how a model can "pass"
grounding — delete whatever it cannot get right) is caught as
incomplete and fed back too. English line names in the summary are
checked through the alias map below (``LINE_ALIASES``); English
names with no alias are reported as unverified, a separate category
that is neither grounded nor ungrounded.

A second, structured phase then asks for the Shinjuku lines as JSON
under an output schema whose per-item enum is *dynamic*
(``enum_from``): the allowed values are exactly the line names the
tools returned during that run, so an invented line fails validation
and is fed back through the runtime's correction loop.

Usage:  TRAVEL_MCP_PROJECT_DIR=/path/to/langgraph-mcp-travel-agent \
        python examples/travel_agent.py

``TRAVEL_MCP_PROJECT_DIR`` is the path to a checkout of the separate
langgraph-mcp-travel-agent project: the example launches
``src/live_server.py`` and ``src/local_server.py`` from it with that
checkout's own interpreter, ``.venv/bin/python``, so the checkout
needs its dependencies installed in a ``.venv``. A local Ollama server
(``ollama serve``) is required as well.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from handwritten_agent_runtime.grounding_rail import extract_line_names, rail_config
from handwritten_agent_runtime.mcp_client import McpStdioClient, register_mcp_tools
from handwritten_agent_runtime.models import OllamaModel
from handwritten_agent_runtime.runtime import Agent, ToolRegistry, format_trace

# Location of the travel MCP project checkout; nothing is assumed
# about the machine this runs on.
PROJECT_DIR_ENV = "TRAVEL_MCP_PROJECT_DIR"

QUESTION = (
    "I'm planning a day trip in Tokyo. Please do all of the following "
    "using the tools: "
    "(1) Check the weather in Tokyo with get_weather. "
    "(2) List the rail lines serving Shinjuku station (新宿) with "
    "station_lines. "
    "(3) Find the rail route from 新宿 to 浅草 with find_rail_route. "
    "(4) Estimate the budget with estimate_budget for 2 people, with "
    "items: a museum ticket costing 1000 JPY per person and lunch "
    "costing 1500 JPY per person. "
    "Then summarize the plan, mentioning anything that failed."
)

SYSTEM_PROMPT = (
    "You are a travel assistant. Your only tools are the travel tools "
    "provided. Call the tools the user asks for, read their results "
    "(including errors), and summarize faithfully — never invent "
    "numbers a tool did not return."
)

STRUCTURED_QUESTION = (
    "Use station_lines to list the rail lines serving Shinjuku (新宿). "
    "Then reply with ONLY a JSON object of the form "
    '{"lines": ["<line name>", ...]} containing exactly the line '
    "names the tool returned, in Japanese, nothing else."
)

STRUCTURED_SCHEMA = {
    "type": "object",
    "required": ["lines"],
    "properties": {
        "lines": {
            "type": "array",
            "items": {"type": "string", "enum_from": "lines"},
        }
    },
}


def _lines_from_corpus(texts: list[str]) -> list[str]:
    return extract_line_names("\n".join(texts))


# English name -> the Japanese name the tools use. English claims in
# the summary are verified through this map; a name with no entry is
# reported as unverified rather than silently passed.
LINE_ALIASES = {
    "Yamanote Line": "山手線",
    "Chuo Line": "中央線",
    "Chuo Rapid Line": "中央線",
    "Saikyo Line": "埼京線",
    "Shonan-Shinjuku Line": "湘南新宿ライン",
    "Keio Line": "京王線",
    "Keio New Line": "京王新線",
    "Odakyu Line": "小田原線",
    "Odawara Line": "小田原線",
    "Shinjuku Line": "新宿線",
    "Oedo Line": "大江戸線",
    "Marunouchi Line": "丸ノ内線",
    "Seibu-Shinjuku Line": "西武新宿線",
    "Meguro Line": "目黒線",
}


def _required_lines(texts: list[str]) -> list[str]:
    """Coverage requirement: the lines station_lines itself returned.

    The station_lines tool result is a JSON object with a "lines"
    array; other tool results (routes, weather) mention lines too,
    but the summary is only *required* to cover the station's lines.
    """
    required: list[str] = []
    for text in texts:
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("lines"), list):
            for name in data["lines"]:
                if isinstance(name, str) and name not in required:
                    required.append(name)
    return required


def main() -> int:
    root = os.environ.get(PROJECT_DIR_ENV)
    if not root:
        print(
            f"set {PROJECT_DIR_ENV} to a checkout of the "
            "langgraph-mcp-travel-agent project (with its .venv) to run "
            "this example",
            file=sys.stderr,
        )
        return 2
    project_dir = Path(root).expanduser()
    project_python = project_dir / ".venv/bin/python"
    if not project_python.exists():
        print(f"travel project venv not found at {project_python}", file=sys.stderr)
        return 2

    registry = ToolRegistry()
    clients = []
    try:
        for server in ("live_server.py", "local_server.py"):
            client = McpStdioClient(
                [str(project_python), str(project_dir / "src" / server)]
            )
            client.start()
            clients.append(client)
            # Both servers are local, read-only lookups (weather, lines,
            # routes, fares, budget arithmetic) and the prompt names
            # their tools directly, so this example explicitly opts out
            # of the bridge's safe defaults (server-name namespacing
            # and per-call approval). Do not copy this for servers
            # whose tools have side effects.
            names = register_mcp_tools(
                registry, client, prefix="", approval_required=False
            )
            print(f"{server}: registered {names}")
    except Exception as exc:
        print(f"failed to start MCP servers: {exc}", file=sys.stderr)
        for client in clients:
            client.close()
        return 2

    try:
        agent = Agent(
            model=OllamaModel(model="qwen2.5:3b-instruct"),
            registry=registry,
            max_steps=8,
            tool_timeout_s=60,
            max_tool_result_chars=8000,
        )
        result = agent.run(
            QUESTION,
            system_prompt=SYSTEM_PROMPT,
            grounding="retry",
            grounding_config=rail_config(LINE_ALIASES),
            required_points=_required_lines,
        )
        print(format_trace(result.trace))
        print(f"\nstop_reason: {result.stop_reason}")
        print(f"answer: {result.answer}")
        if result.usage is not None:
            print(f"usage (est): {result.usage.to_dict()}")

        checks = [e for e in result.trace if e.kind == "grounding_check"]
        print("\n--- grounding + coverage (main run) ---")
        if checks:
            first = checks[0].data
            first_ungrounded = [
                c["text"] for c in first.get("ungrounded", [])
            ]
            first_unverified = [
                c["text"] for c in first.get("unverified", [])
            ]
            first_missing = first.get("coverage", {}).get("missing", [])
            print(
                "first check: "
                f"{first.get('grounded')}/{first.get('total')} grounded; "
                f"ungrounded: {first_ungrounded or 'none'}; "
                f"unverified: {first_unverified or 'none'}; "
                f"coverage missing: {first_missing or 'none'}"
            )
            print(f"checks performed: {len(checks)}")
        if result.grounding_report is not None:
            report = result.grounding_report
            print(
                "final grounding: "
                f"{len(report.grounded)}/{report.total} grounded; "
                "ungrounded: "
                f"{[c.text for c in report.ungrounded] or 'none'}; "
                "unverified: "
                f"{[c.text for c in report.unverified] or 'none'}"
            )
        if result.coverage_report is not None:
            coverage = result.coverage_report
            print(
                "final coverage: "
                f"{len(coverage.present)}/{coverage.total} required "
                f"lines present; missing: {coverage.missing or 'none'}"
            )

        print("\n--- structured phase (dynamic enum) ---")
        structured = agent.run(
            STRUCTURED_QUESTION,
            system_prompt=SYSTEM_PROMPT,
            output_schema=STRUCTURED_SCHEMA,
            enum_bindings={"lines": _lines_from_corpus},
        )
        print(format_trace(structured.trace))
        print(f"stop_reason: {structured.stop_reason}")
        print(f"output: {json.dumps(structured.output, ensure_ascii=False)}")
        if structured.validation_errors:
            print(f"validation_errors: {structured.validation_errors}")
        return 0
    finally:
        for client in clients:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
