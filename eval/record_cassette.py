"""Record a real Ollama run into a replay cassette.

Runs one fixed short question against the live model with a
:class:`~src.models.RecordingModel` wrapped around it and saves the
cassette to ``eval/cassettes/ollama-calc-1.json``. The replay test
(``tests/test_replay.py``) plays that cassette back fully offline
and asserts the run reproduces exactly — so this live behaviour is
pinned as a deterministic regression test.

The run setup here (registry, prompt, max_steps, no system prompt)
must match the replay test exactly, or strict replay will —
correctly — report a mismatch.

Reproduction: start Ollama (``ollama serve``), then
``.venv/bin/python eval/record_cassette.py``. The script warms the
model up first; a cold-start failure here is infrastructure, and the
script says so instead of recording a broken cassette.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import OllamaModel, RecordingModel  # noqa: E402
from src.runtime import Agent  # noqa: E402
from src.tools import build_registry  # noqa: E402

MODEL = "qwen2.5:3b-instruct"
BASE_URL = "http://127.0.0.1:11434"
QUESTION = "What is 123 * 45 + 6? Use the calculator tool."
CASSETTE_PATH = Path(__file__).resolve().parent / "cassettes" / "ollama-calc-1.json"


def warm_up() -> None:
    body = json.dumps(
        {"model": MODEL, "prompt": "Reply with the single word: ready",
         "stream": False}
    ).encode("utf-8")
    request = urllib.request.Request(
        BASE_URL + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as resp:
        json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        warm_up()
    except Exception as exc:
        print(
            f"warm-up failed ({exc}); is `ollama serve` running? "
            "This is an infrastructure failure — no cassette recorded.",
            file=sys.stderr,
        )
        return 2
    recorder = RecordingModel(OllamaModel(model=MODEL))
    agent = Agent(
        model=recorder,
        registry=build_registry(),
        max_steps=6,
        tool_timeout_s=30,
    )
    result = agent.run(QUESTION)
    if result.stop_reason != "final_answer" or not result.answer:
        print(
            f"live run did not complete cleanly "
            f"(stop_reason={result.stop_reason}); not recording.",
            file=sys.stderr,
        )
        return 1
    recorder.save(CASSETTE_PATH)
    print(f"recorded {len(recorder.records)} exchange(s) to {CASSETTE_PATH}")
    print(f"answer: {result.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
