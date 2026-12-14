"""Workspace sandbox tools: file access jailed to one directory tree.

Four tools — ``list_dir``, ``read_file``, ``write_file``,
``search_files`` — registered into a normal
:class:`~handwritten_agent_runtime.runtime.ToolRegistry` by :func:`build_workspace_registry`.

The jail: every path a tool receives is resolved against the
configured workspace root — ``..`` segments, absolute paths and
symlinks are all fully resolved — and anything that lands outside the
root is rejected with an error *before* the filesystem is touched.
Read tools are marked ``read_only``; ``write_file`` is marked
``approval_required`` by default, tying it into the runtime's approval
hook (read/write separation).

Guardrails: reads are size-capped (with a truncation marker), binary
files are refused (NUL-byte detection), writes are size-capped and may
only create or overwrite regular files whose resolved path stays
inside the jail.

``search_files`` is exact substring search first; when that finds
nothing it falls back to token-overlap ranking (the same tokenisation
as the bundled ``kb_search``): files are scored by how many of the
query's tokens they contain, and the best approximate matches are
returned clearly labelled as approximate. An exact-substring miss with
a long natural-language query — a model's most common search habit —
therefore still gives the model something to work with, plus a hint
that shorter keyword queries match better.

**This is a path jail, not an OS sandbox.** It constrains the paths
these tools will touch; it does not isolate the process, the network,
or anything else. A caller with arbitrary code execution does not need
these tools to escape — the jail exists so a *model* driving the tools
cannot wander the filesystem by accident or by prompt injection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .runtime import ToolRegistry
from .tools import _tokens as _tokenize

DEFAULT_MAX_READ_CHARS = 20_000
DEFAULT_MAX_WRITE_CHARS = 100_000
DEFAULT_MAX_SEARCH_MATCHES = 50
DEFAULT_MAX_SEARCH_FILE_CHARS = 200_000
_BINARY_SNIFF_BYTES = 8192


class WorkspaceError(ValueError):
    """A workspace access was rejected (jail escape, binary, too big)."""


class Workspace:
    """A jailed view of one directory tree."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise WorkspaceError(
                f"workspace root is not a directory: {root}"
            )

    # -- jail ----------------------------------------------------------------

    def resolve(self, requested: str) -> Path:
        """Resolve ``requested`` inside the jail or raise WorkspaceError.

        Absolute paths are honoured only when they resolve inside the
        root; relative paths are taken relative to the root. Symlinks
        are resolved before the containment check, so a symlink inside
        the jail that points outside is an escape, not a door.
        """
        if not isinstance(requested, str) or not requested:
            raise WorkspaceError("path must be a non-empty string")
        candidate = Path(requested)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceError(
                f"path escapes the workspace: {requested!r}"
            )
        return resolved

    def display(self, path: Path) -> str:
        """Render a jailed path relative to the root for tool output."""
        try:
            return str(path.relative_to(self.root)) or "."
        except ValueError:
            return str(path)


def _read_text_guarded(
    path: Path, max_chars: Optional[int]
) -> tuple[str, bool, int]:
    """Read a file as text with binary refusal and an optional cap.

    Returns ``(text, truncated, total_chars)``. Raises WorkspaceError
    for binary or undecodable content.
    """
    raw = path.read_bytes()
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        raise WorkspaceError(f"refusing to read binary file: {path.name}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkspaceError(
            f"refusing to read non-UTF-8 file: {path.name} ({exc})"
        ) from exc
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars], True, len(text)
    return text, False, len(text)


def build_workspace_registry(
    root: str | Path,
    *,
    max_read_chars: int = DEFAULT_MAX_READ_CHARS,
    max_write_chars: int = DEFAULT_MAX_WRITE_CHARS,
    write_approval_required: bool = True,
) -> ToolRegistry:
    """Build a registry with the four workspace tools jailed to ``root``."""
    workspace = Workspace(root)
    registry = ToolRegistry()

    @registry.tool(read_only=True)
    def list_dir(path: str = ".") -> str:
        """List the entries of a directory inside the workspace (names with / for directories)."""
        target = workspace.resolve(path)
        if not target.is_dir():
            raise WorkspaceError(f"not a directory: {path!r}")
        entries = sorted(target.iterdir(), key=lambda p: p.name)
        if not entries:
            return f"{workspace.display(target)}: (empty)"
        lines = []
        for entry in entries:
            suffix = "/" if entry.is_dir() else ""
            lines.append(entry.name + suffix)
        return "\n".join(lines)

    @registry.tool(read_only=True)
    def read_file(path: str) -> str:
        """Read a UTF-8 text file inside the workspace (long files are truncated with a marker)."""
        target = workspace.resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"not a file: {path!r}")
        text, truncated, total = _read_text_guarded(target, max_read_chars)
        if truncated:
            text += (
                f"\n... [truncated: file is {total} chars, "
                f"showing the first {max_read_chars}]"
            )
        return text

    @registry.tool(approval_required=write_approval_required)
    def write_file(path: str, content: str) -> str:
        """Write a text file inside the workspace, creating parent directories (requires approval)."""
        if len(content) > max_write_chars:
            raise WorkspaceError(
                f"content too large: {len(content)} chars, "
                f"limit is {max_write_chars}"
            )
        target = workspace.resolve(path)
        if target.exists() and not target.is_file():
            raise WorkspaceError(f"not a regular file: {path!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-check after creating parents: a symlinked parent created
        # concurrently is out of scope, but the resolved target was
        # already verified inside the jail before this point.
        target.write_text(content, encoding="utf-8")
        return (
            f"wrote {len(content)} chars to {workspace.display(target)}"
        )

    def _searchable_files(base: Path) -> list[tuple[str, str]]:
        """(display path, text) for every readable text file under base.

        Symlinks and files resolving outside the jail are invisible;
        binary or unreadable files are skipped.
        """
        files: list[tuple[str, str]] = []
        candidates = [base] if base.is_file() else sorted(base.rglob("*"))
        for candidate in candidates:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(workspace.root):
                continue  # a symlink that escapes is invisible here
            try:
                text, _, _ = _read_text_guarded(
                    resolved, DEFAULT_MAX_SEARCH_FILE_CHARS
                )
            except (WorkspaceError, OSError):
                continue  # binary or unreadable files are skipped
            files.append((workspace.display(resolved), text))
        return files

    def _snippet(line: str) -> str:
        snippet = line.strip()
        return snippet[:160] + "..." if len(snippet) > 160 else snippet

    def _approximate_search(
        query: str, files: list[tuple[str, str]]
    ) -> Optional[str]:
        """Token-overlap fallback for a zero-hit exact search.

        Files are ranked by token coverage (how many of the query's
        distinct tokens they contain); the best files contribute their
        highest-overlap lines. Returns None when no file shares a
        single token with the query.
        """
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return None
        ranked: list[tuple[float, int, str, str]] = []
        for display, text in files:
            file_tokens = _tokenize(text)
            matched = query_tokens.intersection(file_tokens)
            if not matched:
                continue
            coverage = len(matched) / len(query_tokens)
            occurrences = sum(file_tokens.count(t) for t in matched)
            ranked.append((coverage, occurrences, display, text))
        if not ranked:
            return None
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        lines = [
            f"no exact matches for {query!r} "
            "(hint: shorter keyword queries often match better).",
            "Approximate matches by token overlap (best first):",
        ]
        for coverage, _occ, display, text in ranked[:3]:
            matched = query_tokens.intersection(_tokenize(text))
            lines.append(
                f"{display} (matched {len(matched)} of "
                f"{len(query_tokens)} query terms):"
            )
            scored_lines = []
            for line_no, line in enumerate(text.splitlines(), start=1):
                hits = len(matched.intersection(_tokenize(line)))
                if hits:
                    scored_lines.append((hits, line_no, line))
            scored_lines.sort(key=lambda item: (-item[0], item[1]))
            for _hits, line_no, line in sorted(
                scored_lines[:3], key=lambda item: item[1]
            ):
                lines.append(f"{display}:{line_no}: {_snippet(line)}")
        return "\n".join(lines)

    @registry.tool(read_only=True)
    def search_files(query: str, path: str = ".") -> str:
        """Search text files under a workspace directory (exact substring first; on zero hits, token-overlap approximate matches)."""
        if not query:
            raise WorkspaceError("query must be a non-empty string")
        base = workspace.resolve(path)
        if not base.is_dir():
            raise WorkspaceError(f"not a directory: {path!r}")
        files = _searchable_files(base)
        needle = query.lower()
        matches: list[str] = []
        for display, text in files:
            if len(matches) >= DEFAULT_MAX_SEARCH_MATCHES:
                break
            for line_no, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    matches.append(f"{display}:{line_no}: {_snippet(line)}")
                    if len(matches) >= DEFAULT_MAX_SEARCH_MATCHES:
                        break
        if matches:
            suffix = (
                f"\n... [stopped at {DEFAULT_MAX_SEARCH_MATCHES} matches]"
                if len(matches) >= DEFAULT_MAX_SEARCH_MATCHES
                else ""
            )
            return "\n".join(matches) + suffix
        approximate = _approximate_search(query, files)
        if approximate is not None:
            return approximate
        return (
            f"no matches for {query!r}. Hint: try shorter keywords — "
            "exact search needs the whole query to appear on one line, "
            "and the token-overlap fallback found nothing either."
        )

    return registry


__all__ = [
    "DEFAULT_MAX_READ_CHARS",
    "DEFAULT_MAX_WRITE_CHARS",
    "Workspace",
    "WorkspaceError",
    "build_workspace_registry",
]
