"""Example grounding vocabulary: Japanese rail-line names.

A plugin for :mod:`handwritten_agent_runtime.grounding`, used by the
travel example and its tests. It adds two name kinds to the generic
quantity vocabulary (:data:`~handwritten_agent_runtime.grounding.GENERIC`):

- **line names (Japanese)** — Japanese/ASCII character runs are split
  on particles and punctuation, and each segment contributes the name
  ending at its first 線 (e.g. 東京メトロ副都心線, 丸ノ内線). A line
  claim is grounded when the claimed name appears verbatim in the
  tool corpus (so 丸ノ内線 is grounded by a corpus containing
  東京メトロ丸ノ内線).
- **line names (English)** — capitalized names of the form
  "<Name> Line" (e.g. "Meguro Line", "Tokyo Metro Meguro Line").
  The tool corpus is usually Japanese, so an English claim is
  verified through the config's *alias map*
  (``{"Meguro Line": "目黒線"}``): the claim — or the claim with
  leading words stripped one at a time ("Tokyo Metro Meguro Line" ->
  "Meguro Line") — is looked up, and the Japanese name is checked
  against the corpus. An English claim with **no alias coverage** is
  reported as *unverified*, never silently counted as grounded.

The alias map verifies names, not operators: a real line attributed to
the wrong operator is "grounded" by this check.

Usage::

    from handwritten_agent_runtime.grounding_rail import rail_config
    agent.run(question, grounding="warn",
              grounding_config=rail_config({"Meguro Line": "目黒線"}))
"""

from __future__ import annotations

import re
from typing import Mapping, Optional

from .grounding import GENERIC, GroundingConfig, NameKind, Vocabulary

# Rail line names end in 線. Extraction: take maximal runs of
# Japanese/ASCII word characters, split them on particles and
# punctuation (とはがをにへもや・、…), and let each segment contribute
# the candidate ending at its first 線. Generic words that merely end
# in 線 (路線 "route", 各線 "each line", …) are stoplisted, as is the
# possessive pattern …の路線 ("the lines of …").
_RUN_RE = re.compile(r"[A-Za-z0-9぀-ヿ一-鿿ー・]{2,}")
_SPLIT_RE = re.compile(r"[とはがをにへもや・、\s]+")
_LINE_STOPLIST = {"路線", "各線", "全線", "この線", "同線"}
_LINE_LEADING_JUNK = "の「」『』（）()"

# English rail-line names: one to four capitalized words ending in
# "Line". Sentence glue that happens to be capitalized ("Take the ...",
# "The ...") is stripped from the front of a match.
_EN_LINE_RE = re.compile(r"\b((?:[A-Z][A-Za-z0-9]*\s+){1,4}Line)\b")
_EN_LEADING_STOP = {
    "a", "an", "the", "this", "that", "take", "use", "using", "ride",
    "get", "from", "to", "on", "in", "via", "then", "and", "or",
}


def _clean_line_name(raw: str) -> Optional[str]:
    name = raw.lstrip(_LINE_LEADING_JUNK)
    if len(name) < 2 or name in _LINE_STOPLIST:
        return None
    if name.endswith("の路線"):
        return None  # "the lines of X" — generic, not a name
    return name


def extract_line_names(text: str) -> list[str]:
    """All rail-line names (…線) in ``text``, in order, de-duplicated."""
    names: list[str] = []
    for run in _RUN_RE.finditer(text or ""):
        for piece in _SPLIT_RE.split(run.group(0)):
            idx = piece.find("線")
            if idx < 1:
                continue
            name = _clean_line_name(piece[: idx + 1])
            if name is not None and name not in names:
                names.append(name)
    return names


def extract_english_line_names(text: str) -> list[str]:
    """English "<Name> Line" names in ``text``, in order, de-duplicated."""
    names: list[str] = []
    for match in _EN_LINE_RE.finditer(text or ""):
        words = match.group(1).split()
        while len(words) > 2 and words[0].lower() in _EN_LEADING_STOP:
            words.pop(0)
        name = " ".join(words)
        if name != "Line" and name not in names:
            names.append(name)
    return names


def verify_english_line(name: str, corpus: str, aliases: Mapping[str, str]) -> str:
    """"grounded" — the name itself, or its alias target, is in the
    corpus. "ungrounded" — an alias covers the name but its target is
    absent from the corpus. "unverified" — no alias coverage at all.
    """
    if name in corpus:
        return "grounded"
    lowered = {key.lower(): value for key, value in aliases.items()}
    words = name.split()
    # Try the full name, then strip leading (operator) words one at a
    # time: "Tokyo Metro Meguro Line" -> "Metro Meguro Line" ->
    # "Meguro Line". At least two words ("X Line") must remain.
    for start in range(0, max(0, len(words) - 1)):
        candidate = " ".join(words[start:])
        target = aliases.get(candidate) or lowered.get(candidate.lower())
        if target is not None:
            return "grounded" if target in corpus else "ungrounded"
    return "unverified"


def _line_covered(point: str, answer_lines: list[str]) -> bool:
    # Mentioned under a shorter/longer name variant still counts as
    # covered: coverage asks "was it mentioned at all"; the exact-name
    # discipline is grounding's job.
    if not point.endswith("線"):
        return False
    return any(line in point or point in line for line in answer_lines)


RAIL = GENERIC.extended(
    "rail",
    names=(
        NameKind("line", extract_line_names, covers=_line_covered),
        NameKind("line_en", extract_english_line_names, verify=verify_english_line),
    ),
)


def rail_config(
    aliases: Optional[Mapping[str, str]] = None, vocabulary: Vocabulary = RAIL
) -> GroundingConfig:
    """A :class:`GroundingConfig` for :data:`RAIL` with English aliases."""
    return GroundingConfig(vocabulary=vocabulary, aliases=dict(aliases or {}))


def required_line_names(corpus_texts: list[str]) -> list[str]:
    """Derive required points from a corpus: every line name in it."""
    return extract_line_names("\n".join(t for t in corpus_texts if t))


__all__ = [
    "RAIL",
    "extract_english_line_names",
    "extract_line_names",
    "rail_config",
    "required_line_names",
    "verify_english_line",
]
