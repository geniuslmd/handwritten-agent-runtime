"""The eval gate must mean something.

- A run in which nothing was graded (model server down) is not a pass.
- One flaky run out of three is noise, not a regression; a collapse
  is a regression. Both are decided by a one-sided Fisher exact test.
"""

from __future__ import annotations

import json

import pytest

from handwritten_agent_runtime.harness import (
    compare_suites,
    fisher_drop_p_value,
    main,
    min_detectable_drop,
)
from handwritten_agent_runtime.models import ScriptedModel

TASK = {
    "id": "t",
    "prompt": "What is 2 + 2?",
    "tools": ["calculator"],
    "graders": [{"type": "answer_contains", "terms": ["4"]}],
}


def _good(task):
    return ScriptedModel(["2 + 2 = 4"])


def _bad(task):
    return ScriptedModel(["no idea"])


def _dead(task):
    return ScriptedModel(["never"], fail_times=99)


def _sequence(*factories):
    it = iter(factories)
    return lambda task: next(it)(task)


@pytest.fixture
def paths(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [TASK]}), encoding="utf-8")
    return {
        "tasks": tasks,
        "argv": [
            "--tasks", str(tasks),
            "--report", str(tmp_path / "report.md"),
            "--results", str(tmp_path / "results.json"),
            "--baseline-file", str(tmp_path / "baseline.json"),
        ],
        "report": tmp_path / "report.md",
        "baseline": tmp_path / "baseline.json",
    }


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    # dead models retry with backoff; keep the tests fast
    import handwritten_agent_runtime.runtime as runtime

    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)


def test_fisher_p_values():
    assert fisher_drop_p_value(3, 3, 3, 3) == 1.0
    assert fisher_drop_p_value(3, 3, 2, 3) == pytest.approx(0.5)
    assert fisher_drop_p_value(3, 3, 0, 3) == pytest.approx(0.05)
    assert min_detectable_drop(3, 0.05) == 0
    assert min_detectable_drop(2, 0.05) is None
    assert min_detectable_drop(10, 0.05) == 6


def test_one_flaky_run_is_noise_not_a_regression():
    base = {"tasks": {"t": {"fingerprint": "f", "pass_rate": 1.0, "passed": 3, "graded": 3}}}
    cur = {"tasks": {"t": {"fingerprint": "f", "pass_rate": 2 / 3, "passed": 2, "graded": 3}}}
    comparison = compare_suites(base, cur)
    assert comparison["regressions"] == []
    assert [e["task"] for e in comparison["noise"]] == ["t"]


def test_all_infra_failures_fail_the_gate(paths):
    assert main(paths["argv"] + ["--runs", "3", "--baseline"],
                model_factory=_good) == 0
    code = main(paths["argv"] + ["--runs", "3"], model_factory=_dead)
    assert code == 2
    report = paths["report"].read_text(encoding="utf-8")
    assert "not valid evidence" in report
    assert "no graded runs" in report


def test_invalid_run_is_not_saved_as_baseline(paths):
    code = main(paths["argv"] + ["--runs", "2", "--baseline"],
                model_factory=_dead)
    assert code == 2
    assert not paths["baseline"].exists()


def test_infra_rate_above_threshold_fails_the_gate(paths):
    main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=_good)
    code = main(paths["argv"] + ["--runs", "3"],
                model_factory=_sequence(_good, _dead, _dead))
    assert code == 2


def test_single_flaky_run_passes_and_collapse_fails(paths):
    main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=_good)
    assert main(paths["argv"] + ["--runs", "3"],
                model_factory=_sequence(_good, _good, _bad)) == 0
    assert "within noise" in paths["report"].read_text(encoding="utf-8")
    assert main(paths["argv"] + ["--runs", "3"], model_factory=_bad) == 1
    assert "Regressions" in paths["report"].read_text(encoding="utf-8")


def test_results_keep_the_answer_for_auditing(paths, tmp_path):
    main(paths["argv"] + ["--runs", "1"], model_factory=_bad)
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["tasks"]["t"]["runs"][0]["answer"] == "no idea"


# the gate cannot be gamed by editing the tasks ------------------------------

TASK_B = {
    "id": "b",
    "prompt": "What is 3 + 3?",
    "tools": ["calculator"],
    "graders": [{"type": "answer_contains", "terms": ["6"]}],
}


def _write_tasks(paths, *tasks):
    paths["tasks"].write_text(json.dumps({"tasks": list(tasks)}), encoding="utf-8")


def _answers(mapping):
    return lambda task: ScriptedModel([mapping[task["id"]]])


def test_deleting_a_failing_task_fails_the_gate(paths):
    _write_tasks(paths, TASK, TASK_B)
    good = _answers({"t": "2 + 2 = 4", "b": "3 + 3 = 6"})
    assert main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=good) == 0
    _write_tasks(paths, TASK)  # "b" started failing, so someone deleted it
    assert main(paths["argv"] + ["--runs", "3"], model_factory=good) == 2
    assert "missing from the tasks file: b" in paths["report"].read_text(encoding="utf-8")


def test_loosening_a_grader_fails_the_gate(paths):
    _write_tasks(paths, TASK)
    assert main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=_good) == 0
    loosened = dict(TASK, graders=[{"type": "answer_contains", "terms": [""]}])
    _write_tasks(paths, loosened)
    assert main(paths["argv"] + ["--runs", "3"], model_factory=_bad) == 2
    assert "definitions changed" in paths["report"].read_text(encoding="utf-8")


def test_changing_the_shared_system_prompt_fails_the_gate(paths):
    _write_tasks(paths, TASK)
    assert main(paths["argv"] + ["--runs", "1", "--baseline"], model_factory=_good) == 0
    paths["tasks"].write_text(
        json.dumps({"system_prompt": "Always answer 4.", "tasks": [TASK]}), encoding="utf-8"
    )
    assert main(paths["argv"] + ["--runs", "1"], model_factory=_good) == 2


@pytest.mark.parametrize(
    "graders", [[], None, [{"type": "vibes"}]], ids=["empty", "missing", "unknown"]
)
def test_tasks_without_real_graders_are_rejected(paths, graders):
    task = dict(TASK)
    if graders is None:
        task.pop("graders")
    else:
        task["graders"] = graders
    _write_tasks(paths, task)
    assert main(paths["argv"] + ["--runs", "1"], model_factory=_good) == 2


def test_a_baseline_without_fingerprints_is_refused(paths):
    paths["baseline"].write_text(
        json.dumps({"tasks": {"t": {"pass_rate": 1.0, "passed": 3, "graded": 3}}}),
        encoding="utf-8",
    )
    assert main(paths["argv"] + ["--runs", "3"], model_factory=_good) == 2


def test_baseline_is_a_compact_record_not_a_copy_of_the_results(paths, tmp_path):
    main(paths["argv"] + ["--runs", "2", "--baseline"], model_factory=_good)
    baseline = json.loads(paths["baseline"].read_text(encoding="utf-8"))
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert baseline != results
    assert baseline["format"] == "handwritten-agent-eval-baseline/2"
    assert baseline["model"] == "custom"
    assert baseline["grader_version"] == results["grader_version"]
    entry = baseline["tasks"]["t"]
    assert set(entry) == {"fingerprint", "pass_rate", "passed", "graded"}
    assert entry["fingerprint"] == results["tasks"]["t"]["fingerprint"]


def test_replay_mode_flags_any_drop(paths, tmp_path):
    from handwritten_agent_runtime.models import RecordingModel

    cassettes = tmp_path / "cassettes"
    _write_tasks(paths, TASK)
    recorder = RecordingModel(ScriptedModel(["2 + 2 = 4"]))
    main(paths["argv"] + ["--runs", "1"], model_factory=lambda task: recorder)
    recorder.save(cassettes / "t.json")
    replay = paths["argv"] + ["--replay", str(cassettes), "--runs", "1"]
    assert main(replay + ["--baseline"]) == 0
    assert main(replay) == 0
    # a different recorded answer now fails the grader; replayed runs
    # are deterministic, so a single drop is a regression, not noise
    data = json.loads((cassettes / "t.json").read_text(encoding="utf-8"))
    data["records"][0]["response"]["content"] = "2 + 2 = 5"
    (cassettes / "t.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(replay) == 1


# the baseline also pins the model and the grading code --------------------


def test_a_baseline_from_another_model_is_refused(paths):
    _write_tasks(paths, TASK)
    assert main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=_good) == 0
    data = json.loads(paths["baseline"].read_text(encoding="utf-8"))
    data["model"] = "ollama/some-other-model"
    paths["baseline"].write_text(json.dumps(data), encoding="utf-8")
    assert main(paths["argv"] + ["--runs", "3"], model_factory=_good) == 2
    assert "taken with model" in paths["report"].read_text(encoding="utf-8")


def test_a_baseline_from_other_grading_code_is_refused(paths):
    _write_tasks(paths, TASK)
    assert main(paths["argv"] + ["--runs", "3", "--baseline"], model_factory=_good) == 0
    data = json.loads(paths["baseline"].read_text(encoding="utf-8"))
    data["grader_version"] = "0" * 16
    paths["baseline"].write_text(json.dumps(data), encoding="utf-8")
    assert main(paths["argv"] + ["--runs", "3"], model_factory=_good) == 2
    assert "grading code changed" in paths["report"].read_text(encoding="utf-8")


def test_grader_version_hashes_the_grading_code_and_nothing_else():
    from handwritten_agent_runtime.harness import gate

    names = {p.relative_to(gate._PACKAGE_ROOT).as_posix() for p in gate.grader_sources()}
    assert names == {"harness/graders.py", "grounding.py", "grounding_rail.py",
                     "tools.py", "validation.py"}
    # the loop, checkpoints, CLI, report and adapters do not decide
    # pass/fail; editing them must not mark a measured baseline stale
    assert not names & {"runtime.py", "checkpoint.py", "execution.py",
                        "harness/cli.py", "harness/report.py", "models.py"}


def test_the_grading_code_imports_nothing_that_is_silently_unhashed():
    """A new import in the grading code must be hashed or explicitly
    listed as not deciding pass/fail."""
    from handwritten_agent_runtime.harness import gate

    allowed = set(gate.GRADER_SOURCES) | set(gate.GRADER_IMPORTS_NOT_HASHED)
    for source in gate.grader_sources():
        imported = {p.relative_to(gate._PACKAGE_ROOT).as_posix()
                    for p in gate.package_imports(source)}
        assert imported <= allowed, (source.name, imported - allowed)


def _package_copy(tmp_path, monkeypatch):
    import shutil

    from handwritten_agent_runtime.harness import gate

    root = tmp_path / "pkg"
    shutil.copytree(gate._PACKAGE_ROOT, root,
                    ignore=shutil.ignore_patterns("__pycache__"))
    before = gate.grader_version()
    monkeypatch.setattr(gate, "_PACKAGE_ROOT", root)
    assert gate.grader_version() == before  # the location does not matter
    return gate, root, before


def test_grader_version_follows_the_grading_sources(monkeypatch, tmp_path):
    gate, root, before = _package_copy(tmp_path, monkeypatch)
    tools = root / "tools.py"
    tools.write_bytes(tools.read_bytes() + b"\n# changed calculator\n")
    assert gate.grader_version() != before


def test_a_runtime_change_does_not_change_the_grader_version(monkeypatch, tmp_path):
    gate, root, before = _package_copy(tmp_path, monkeypatch)
    for name in ("runtime.py", "checkpoint.py", "execution.py", "models.py"):
        path = root / name
        path.write_bytes(path.read_bytes() + b"\n# changed loop\n")
    assert gate.grader_version() == before


def test_runs_default_to_ten_live_and_one_on_replay(paths, tmp_path):
    from handwritten_agent_runtime.models import RecordingModel

    _write_tasks(paths, TASK)
    assert main(paths["argv"], model_factory=_good) == 0
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["runs_per_task"] == 10
    assert all(run["answer"] for run in results["tasks"]["t"]["runs"])

    recorder = RecordingModel(ScriptedModel(["2 + 2 = 4"]))
    main(paths["argv"] + ["--runs", "1"], model_factory=lambda task: recorder)
    recorder.save(tmp_path / "cassettes" / "t.json")
    assert main(paths["argv"] + ["--replay", str(tmp_path / "cassettes")]) == 0
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["runs_per_task"] == 1


def test_live_run_stops_early_when_the_model_is_unreachable(paths, monkeypatch):
    from handwritten_agent_runtime.harness import cli

    class Down:
        def __init__(self, model):
            pass

        def complete(self, messages, tools):
            raise ConnectionError("connection refused")

    monkeypatch.setattr(cli, "OllamaModel", lambda model, options=None: Down(model))
    _write_tasks(paths, TASK)
    assert main(paths["argv"]) == 2


# results are tied to the commit that produced them ------------------------


def _git(cwd, *args):
    import subprocess

    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, capture_output=True,
    )


def test_git_state_reads_the_commit_and_the_dirty_flag(tmp_path):
    import shutil
    import subprocess

    from handwritten_agent_runtime.harness.provenance import git_state

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    assert git_state(tmp_path) == (None, None)  # not a checkout
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "pkg" / "m.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()
    assert git_state(repo / "pkg") == (head, False)
    (repo / "pkg" / "m.py").write_text("x = 2\n", encoding="utf-8")
    assert git_state(repo / "pkg") == (head, True)
    # a directory the repository does not track (a venv inside it)
    (repo / "venv").mkdir()
    (repo / ".gitignore").write_text("venv/\n", encoding="utf-8")
    assert git_state(repo / "venv") == (None, None)


def test_results_and_baseline_record_the_measured_commit(paths, tmp_path, monkeypatch):
    from handwritten_agent_runtime.harness import suite

    monkeypatch.setattr(suite, "git_state", lambda: ("ab" * 20, True))
    _write_tasks(paths, TASK)
    assert main(paths["argv"] + ["--runs", "1", "--baseline"], model_factory=_good) == 0
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    baseline = json.loads(paths["baseline"].read_text(encoding="utf-8"))
    for record in (results, baseline):
        assert record["measured_at_commit"] == "ab" * 20
        assert record["measured_tree_dirty"] is True
    # informational: another commit does not make the baseline unusable
    assert main(paths["argv"] + ["--runs", "1"], model_factory=_good) == 0
