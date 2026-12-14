"""Tests for the workspace sandbox tools (handwritten_agent_runtime/workspace_tools.py).

The jail is the point: escapes via ``..``, absolute paths and symlinks
must be rejected before the filesystem outside the root is touched.
Approval behaviour is exercised through the runtime (write_file is
approval_required by default).
"""

from __future__ import annotations

import os

import pytest

from handwritten_agent_runtime.models import ScriptedModel
from handwritten_agent_runtime.runtime import Agent
from handwritten_agent_runtime.workspace_tools import WorkspaceError, build_workspace_registry


@pytest.fixture()
def jail(tmp_path):
    root = tmp_path / "jail"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\nbeta budget line\ngamma\n", encoding="utf-8")
    sub = root / "docs"
    sub.mkdir()
    (sub / "plan.md").write_text("# Plan\nThe budget is 4200 USD.\n", encoding="utf-8")
    # a secret OUTSIDE the jail that no tool may ever reach
    (tmp_path / "secret.txt").write_text("top secret\n", encoding="utf-8")
    return root


def _func(registry, name):
    tool = registry.get(name)
    assert tool is not None
    return tool.func


# jail escapes ------------------------------------------------------------------


def test_dotdot_escape_is_rejected(jail):
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")("../secret.txt")
    with pytest.raises(WorkspaceError):
        _func(registry, "write_file")("../evil.txt", "x")
    with pytest.raises(WorkspaceError):
        _func(registry, "list_dir")("..")


def test_absolute_path_outside_is_rejected(jail, tmp_path):
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")(str(tmp_path / "secret.txt"))
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")("/etc/hostname")


def test_absolute_path_inside_is_allowed(jail):
    registry = build_workspace_registry(jail)
    text = _func(registry, "read_file")(str(jail / "notes.txt"))
    assert "beta budget line" in text


def test_symlink_escape_is_rejected(jail, tmp_path):
    link = jail / "escape.txt"
    try:
        os.symlink(tmp_path / "secret.txt", link)
    except OSError:
        pytest.skip("symlinks unavailable")
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")("escape.txt")
    # search must not see through the symlink either
    result = _func(registry, "search_files")("top secret")
    assert "no matches" in result


def test_symlinked_directory_escape_is_rejected(jail, tmp_path):
    link = jail / "outside"
    try:
        os.symlink(tmp_path, link, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")("outside/secret.txt")


# basic behaviour -----------------------------------------------------------------


def test_write_read_round_trip_inside_jail(jail):
    registry = build_workspace_registry(jail)
    out = _func(registry, "write_file")("docs/new.md", "hello jail")
    assert "wrote" in out
    assert (jail / "docs" / "new.md").read_text(encoding="utf-8") == "hello jail"
    assert _func(registry, "read_file")("docs/new.md") == "hello jail"
    # parent directories are created inside the jail
    _func(registry, "write_file")("a/b/c.txt", "deep")
    assert (jail / "a" / "b" / "c.txt").exists()


def test_list_dir_and_search(jail):
    registry = build_workspace_registry(jail)
    listing = _func(registry, "list_dir")(".")
    assert "notes.txt" in listing
    assert "docs/" in listing
    hits = _func(registry, "search_files")("budget")
    assert "notes.txt:2" in hits
    assert "docs/plan.md:2" in hits
    assert "4200" in hits


def test_read_write_separation_flags(jail):
    registry = build_workspace_registry(jail)
    assert registry.get("read_file").read_only is True
    assert registry.get("list_dir").read_only is True
    assert registry.get("search_files").read_only is True
    assert registry.get("write_file").read_only is False
    assert registry.get("write_file").approval_required is True


# guardrails ------------------------------------------------------------------------


def test_oversized_read_is_truncated_with_marker(jail):
    (jail / "big.txt").write_text("x" * 5000, encoding="utf-8")
    registry = build_workspace_registry(jail, max_read_chars=100)
    text = _func(registry, "read_file")("big.txt")
    assert "[truncated" in text
    assert "5000 bytes" in text
    assert len(text) < 400


def test_binary_read_is_refused(jail):
    (jail / "blob.bin").write_bytes(b"\x89PNG\x00\x01\x02binary")
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")("blob.bin")


def test_oversized_write_is_refused(jail):
    registry = build_workspace_registry(jail, max_write_chars=10)
    with pytest.raises(WorkspaceError):
        _func(registry, "write_file")("f.txt", "x" * 11)
    assert not (jail / "f.txt").exists()


def test_write_to_a_directory_is_refused(jail):
    registry = build_workspace_registry(jail)
    with pytest.raises(WorkspaceError):
        _func(registry, "write_file")("docs", "x")


# approval integration (through the runtime) -----------------------------------------


def test_write_denied_without_approval_callback(jail):
    registry = build_workspace_registry(jail)
    script = [
        {"tool_calls": [{"name": "write_file",
                         "arguments": {"path": "out.txt", "content": "data"}}]},
        "could not write",
    ]
    result = Agent(model=ScriptedModel(script), registry=registry).run("write it")
    tools = [m for m in result.messages if m.role == "tool"]
    assert tools[0].is_error is True
    assert "denied" in tools[0].content
    assert not (jail / "out.txt").exists()


def test_write_allowed_with_approval_callback(jail):
    registry = build_workspace_registry(jail)
    script = [
        {"tool_calls": [{"name": "write_file",
                         "arguments": {"path": "out.txt", "content": "data"}}]},
        "written",
    ]
    agent = Agent(
        model=ScriptedModel(script),
        registry=registry,
        approval_callback=lambda call: True,
    )
    result = agent.run("write it")
    tools = [m for m in result.messages if m.role == "tool"]
    assert tools[0].is_error is False
    assert (jail / "out.txt").read_text(encoding="utf-8") == "data"


# search fallback (token overlap on zero exact hits) -------------------------------


def test_search_fallback_long_sentence_finds_budget_file(tmp_path):
    root = tmp_path / "ws"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "budget.txt").write_text(
        "Project Ares - approved budget\nTotal budget: 4200 USD\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Project Ares\nSee docs for the approved budget.\n",
        encoding="utf-8",
    )
    registry = build_workspace_registry(root)
    # the recorded live failure: a whole sentence as the query; no
    # single line contains it, so exact search misses everything
    result = _func(registry, "search_files")("Project Ares total budget")
    assert "Approximate matches" in result
    assert "docs/budget.txt" in result
    assert "4200" in result
    # the 4/4-term file ranks before the 3/4-term one
    assert result.index("docs/budget.txt") < result.index("README.md")


def test_search_exact_hits_have_no_approximate_label(jail):
    registry = build_workspace_registry(jail)
    result = _func(registry, "search_files")("budget")
    assert "docs/plan.md:2" in result
    assert "Approximate" not in result


def test_search_no_matches_anywhere_includes_hint(jail):
    registry = build_workspace_registry(jail)
    result = _func(registry, "search_files")("zzzqqq nonexistent")
    assert "no matches" in result
    assert "shorter" in result


# check-then-use races ----------------------------------------------------------------


def _swap_parent_after_resolve(monkeypatch, root, outside):
    """Make every resolve() return a checked path, then swap the
    already-validated ``sub`` directory for a symlink pointing outside
    the jail — the window between the check and the use."""
    from handwritten_agent_runtime.workspace_tools import Workspace

    original = Workspace.resolve

    def racing_resolve(self, requested):
        resolved = original(self, requested)
        sub = root / "sub"
        if sub.is_dir() and not sub.is_symlink():
            for child in sub.iterdir():
                child.unlink()
            sub.rmdir()
            sub.symlink_to(outside, target_is_directory=True)
        return resolved

    monkeypatch.setattr(Workspace, "resolve", racing_resolve)


@pytest.fixture
def race(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "notes.txt").write_text("inside", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_text("SECRET", encoding="utf-8")
    registry = build_workspace_registry(root, write_approval_required=False)
    _swap_parent_after_resolve(monkeypatch, root, outside)
    return registry, outside


def test_write_does_not_follow_a_parent_swapped_for_a_symlink(race):
    registry, outside = race
    with pytest.raises(WorkspaceError):
        _func(registry, "write_file")(path="sub/new.txt", content="pwned")
    assert not (outside / "new.txt").exists()


def test_read_does_not_follow_a_parent_swapped_for_a_symlink(race):
    registry, _outside = race
    with pytest.raises(WorkspaceError):
        _func(registry, "read_file")(path="sub/notes.txt")


def test_list_does_not_follow_a_dir_swapped_for_a_symlink(race):
    registry, _outside = race
    with pytest.raises(WorkspaceError):
        _func(registry, "list_dir")(path="sub")


def test_read_file_reads_only_a_bounded_prefix_of_a_huge_file(tmp_path):
    """The cap must bound the bytes read, not just the text returned."""
    import tracemalloc

    big = tmp_path / "big.txt"
    with open(big, "wb") as fh:
        fh.write(b"line of text\n" * 1000)
        fh.truncate(64 * 1024 * 1024)  # sparse: 64 MB on paper, cheap on disk
    registry = build_workspace_registry(tmp_path, max_read_chars=100)
    read_file = registry.get("read_file").func
    tracemalloc.start()
    try:
        text = read_file("big.txt")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024
    assert text.startswith("line of text\n")
    assert f"file is {64 * 1024 * 1024} bytes" in text


def test_read_file_cap_does_not_split_multibyte_characters(tmp_path):
    (tmp_path / "jp.txt").write_text("あ" * 50, encoding="utf-8")
    registry = build_workspace_registry(tmp_path, max_read_chars=10)
    text = registry.get("read_file").func("jp.txt")
    assert text.startswith("あ" * 10 + "\n... [truncated")
