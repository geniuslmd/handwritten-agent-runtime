# Tools

## Bundled tools (`tools.py`, offline and deterministic)

`calculator` evaluates arithmetic by walking the AST against a whitelist
of operators, functions (`sqrt`, `log`, `sin`, `cos`, `floor`, `ceil`,
`abs`) and constants. It never calls `eval()`, so `__import__('os')` is
rejected structurally, as are exponents above 1000 and a number glued
to a name (`1if`). Integer arithmetic is exact (`123456789*987654321`
is 121932631112635269, and `/` between integers is computed exactly
before it is rounded once), up to 4300 digits; as soon as a float is
involved it is IEEE-754 double precision. Errors are `ValueError`
(rejected input, complex or oversized results, bad function calls) or
`ArithmeticError` (division by zero, float overflow), never a
`TypeError`.

`unit_convert` covers length, weight and temperature with exact
factors. `kb_search` does keyword search over 8 short built-in
documents.

Tests: `tests/test_tools.py`, `tests/test_fuzz.py`.

## Workspace tools (`workspace_tools.py`)

`list_dir`, `read_file`, `write_file`, `search_files`, jailed to a root
directory. Paths are resolved (`..`, absolute paths, symlinks) and
anything outside the root is rejected before the filesystem is touched.
To close the check-then-use window, on platforms with `dir_fd` and
`O_NOFOLLOW` (Linux, macOS) the tools re-walk the resolved path from a
root descriptor without following symlinks, so a directory swapped for
a symlink after the check makes the access fail (tested).

Reads are **bounded**: at most a few bytes per allowed character are
read from disk, never the whole file, and a truncated read says how
large the file is. Binary files are refused, writes are capped and
`approval_required` by default. `search_files` falls back to
token-overlap matches when an exact substring search finds nothing.

**This is a path jail, not an OS sandbox**: it constrains these tools,
not the process or the network.

Tests: `tests/test_workspace.py`.
