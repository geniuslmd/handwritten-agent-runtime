"""Grounding checks: verify an answer's claims against tool results.

A small model that called its tools correctly can still *summarize*
them wrongly — inventing a rail line that was never returned, or a
fare no tool produced. A grounding check attacks exactly that class
of error: it extracts the verifiable claims from the final answer and
checks each one against the concatenated tool-result texts of the
same run.

Claims extracted (configurable via :class:`GroundingConfig`):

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
  reported as *unverified*: a distinct category, neither grounded
  nor ungrounded, and excluded from the grounding rate. It is never
  silently counted as grounded.
- **unit-anchored numbers** — numbers tied to a unit: fares (円,
  JPY), durations (分, minutes), distances (km / mi / miles /
  マイル / ㎞). Bare numbers are *not* claims: models legitimately
  restate the question's own numbers, which never appear in tool
  results. A number claim is grounded when some number in the corpus
  is within ``max(0.05, 1% of the corpus value)`` — wide enough to
  absorb the model's rounding (3.11 for a returned 3.10686, 9.32 for
  9.32058), far too narrow to let an invented fare through.

Grounding is the *precision* side of answer quality: everything the
answer says should be in the books. The recall twin lives in the
same module: :func:`check_coverage` takes required points (named by
the caller, or derived from the tool results — e.g. every line a
station tool returned) and reports which of them the answer failed
to mention. A model can satisfy grounding by *deleting* the items it
cannot get right; coverage is what catches that.
:func:`combined_quality` merges both into one report.

What this cannot do, by construction: it cannot notice that a tool
itself returned wrong data, and it cannot catch *relational* errors —
a real line name attached to the wrong leg of a route, or attributed
to the wrong operator, is "grounded" by this check (the alias map
verifies names, not operators). It catches claims that do not appear
in the books, nothing more.

Used three ways: directly (:func:`check_grounding`,
:func:`check_coverage`), inside the runtime
(``run(..., grounding="warn" | "retry", required_points=...)`` — see
:mod:`handwritten_agent_runtime.runtime`), and as harness graders (``grounding_rate`` and
``coverage_rate`` in :mod:`handwritten_agent_runtime.harness`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

# Rail line names end in 線. Extraction: take maximal runs of
# Japanese/ASCII word characters, split them on particles and
# punctuation (とはがをにへもや・、…), and let each segment contribute
# the candidate ending at its first 線. Generic words that merely end
# in 線 (路線 "route", 各線 "each line", …) are stoplisted, as is the
# possessive pattern …の路線 ("the lines of …").
_RUN_RE = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u4e00-\u9fffー・]{2,}")
_SPLIT_RE = re.compile(r"[とはがをにへもや・、\s]+")
_LINE_STOPLIST = {"路線", "各線", "全線", "この線", "同線"}
_LINE_LEADING_JUNK = "の「」『』（）()"

_NUMBER = r"\d[\d,]*(?:\.\d+)?"
# ASCII units end with a negative lookahead for ASCII letters, not
# \b: "16 minutes" must not yield a phantom "16 mi" distance claim,
# while "7.78kmです" (unit glued to Japanese text) must still match.
_UNIT_PATTERNS: list[tuple[str, "re.Pattern[str]"]] = [
    ("fare_jpy", re.compile(rf"({_NUMBER})\s*円")),
    ("fare_jpy", re.compile(rf"({_NUMBER})\s*JPY(?![A-Za-z])", re.IGNORECASE)),
    ("fare_jpy", re.compile(rf"\bJPY\s*({_NUMBER})", re.IGNORECASE)),
    ("minutes", re.compile(rf"({_NUMBER})\s*分")),
    ("minutes", re.compile(rf"({_NUMBER})\s*minutes?(?![A-Za-z])", re.IGNORECASE)),
    ("distance", re.compile(rf"({_NUMBER})\s*(?:miles|km|mi|マイル|㎞)(?![A-Za-z])", re.IGNORECASE)),
]

_CORPUS_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# English rail-line names: one to four capitalized words ending in
# "Line" ("Yamanote Line", "Tokyo Metro Meguro Line"). Sentence glue
# that happens to be capitalized ("Take the ...", "The ...") is
# stripped from the front of a match.
_EN_LINE_RE = re.compile(r"\b((?:[A-Z][A-Za-z0-9]*\s+){1,4}Line)\b")
_EN_LEADING_STOP = {
    "a", "an", "the", "this", "that", "take", "use", "using", "ride",
    "get", "from", "to", "on", "in", "via", "then", "and", "or",
}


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


@dataclass
class GroundingConfig:
    """Which claim kinds to extract, plus the English alias map.

    ``aliases`` maps an English line name to the Japanese name the
    tools use (``{"Meguro Line": "目黒線"}``). English claims with no
    alias coverage are reported as unverified (see module docstring).
    """

    line_names: bool = True
    english_lines: bool = True
    fares: bool = True
    minutes: bool = True
    distances: bool = True
    aliases: dict[str, str] = field(default_factory=dict)

    def enabled(self, kind: str) -> bool:
        return {
            "line": self.line_names,
            "line_en": self.line_names and self.english_lines,
            "fare_jpy": self.fares,
            "minutes": self.minutes,
            "distance": self.distances,
        }.get(kind, True)


@dataclass
class Claim:
    kind: str  # "line" | "line_en" | "fare_jpy" | "minutes" | "distance"
    text: str  # as it appeared in the answer
    value: Any  # str for lines, float for numbers

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "value": self.value}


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


def _parse_number(raw: str) -> float:
    return float(raw.replace(",", ""))


def extract_claims(
    text: str, config: Optional[GroundingConfig] = None
) -> list[Claim]:
    """Extract the verifiable claims from an answer text."""
    config = config or GroundingConfig()
    claims: list[Claim] = []
    seen: set[tuple[str, Any]] = set()

    def add(kind: str, claim_text: str, value: Any) -> None:
        key = (kind, value)
        if key not in seen:
            seen.add(key)
            claims.append(Claim(kind=kind, text=claim_text, value=value))

    if config.line_names:
        for name in extract_line_names(text):
            add("line", name, name)
    if config.line_names and config.english_lines:
        for name in extract_english_line_names(text):
            add("line_en", name, name)
    for kind, pattern in _UNIT_PATTERNS:
        if not config.enabled(kind):
            continue
        for match in pattern.finditer(text or ""):
            add(kind, match.group(0), _parse_number(match.group(1)))
    return claims


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@dataclass
class GroundingReport:
    claims: list[Claim] = field(default_factory=list)
    grounded: list[Claim] = field(default_factory=list)
    ungrounded: list[Claim] = field(default_factory=list)
    # Claims that could not be checked at all (an English line name
    # with no alias coverage). Excluded from the rate: unknown is not
    # the same as wrong, and never counted as grounded either.
    unverified: list[Claim] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.claims)

    @property
    def verified_total(self) -> int:
        """Claims that were actually checked (grounded + ungrounded)."""
        return len(self.grounded) + len(self.ungrounded)

    @property
    def rate(self) -> float:
        """Fraction of *verified* claims grounded; 1.0 when none were."""
        if self.verified_total == 0:
            return 1.0
        return len(self.grounded) / self.verified_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "grounded": len(self.grounded),
            "ungrounded": [c.to_dict() for c in self.ungrounded],
            "unverified": [c.to_dict() for c in self.unverified],
            "rate": self.rate,
        }


def _corpus_numbers(corpus: str) -> list[float]:
    return [
        _parse_number(m.group(0))
        for m in _CORPUS_NUMBER_RE.finditer(corpus)
    ]


def _number_grounded(value: float, corpus_numbers: list[float]) -> bool:
    for candidate in corpus_numbers:
        tolerance = max(0.05, 0.01 * abs(candidate))
        if abs(value - candidate) <= tolerance:
            return True
    return False


def _verify_english_line(
    name: str, corpus: str, aliases: dict[str, str]
) -> str:
    """Verify an English line name; return the verdict category.

    "grounded" — the name itself, or its alias target, is in the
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


def check_grounding(
    answer: Optional[str],
    corpus_texts: Iterable[str],
    config: Optional[GroundingConfig] = None,
) -> GroundingReport:
    """Check every claim in ``answer`` against the tool-result corpus."""
    config = config or GroundingConfig()
    corpus = "\n".join(t for t in corpus_texts if t)
    numbers = _corpus_numbers(corpus)
    report = GroundingReport()
    for claim in extract_claims(answer or "", config):
        report.claims.append(claim)
        if claim.kind == "line":
            bucket = (
                report.grounded
                if str(claim.value) in corpus
                else report.ungrounded
            )
        elif claim.kind == "line_en":
            verdict = _verify_english_line(
                str(claim.value), corpus, config.aliases
            )
            bucket = {
                "grounded": report.grounded,
                "ungrounded": report.ungrounded,
                "unverified": report.unverified,
            }[verdict]
        else:
            bucket = (
                report.grounded
                if _number_grounded(float(claim.value), numbers)
                else report.ungrounded
            )
        bucket.append(claim)
    return report


# ---------------------------------------------------------------------------
# Coverage — the recall twin of grounding
# ---------------------------------------------------------------------------


@dataclass
class CoverageReport:
    """Which required points an answer covered, and which it omitted."""

    required: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.required)

    @property
    def rate(self) -> float:
        """Fraction of required points present; 1.0 when none required."""
        if not self.required:
            return 1.0
        return len(self.present) / len(self.required)

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": list(self.required),
            "present": list(self.present),
            "missing": list(self.missing),
            "rate": self.rate,
        }


def _point_present(point: str, answer: str, answer_lines: list[str]) -> bool:
    if not point:
        return True
    if point in answer:
        return True
    if point.isascii():
        return point.lower() in answer.lower()
    if point.endswith("線"):
        # mentioned under a shorter/longer name variant still counts
        # as covered: coverage asks "was it mentioned at all", the
        # exact-name discipline is grounding's job.
        return any(
            line in point or point in line for line in answer_lines
        )
    return False


def check_coverage(
    answer: Optional[str], required_points: Iterable[str]
) -> CoverageReport:
    """Check which ``required_points`` appear in ``answer``."""
    report = CoverageReport()
    answer_text = answer or ""
    answer_lines = extract_line_names(answer_text)
    seen: set[str] = set()
    for point in required_points:
        point = str(point)
        if point in seen:
            continue
        seen.add(point)
        report.required.append(point)
        if _point_present(point, answer_text, answer_lines):
            report.present.append(point)
        else:
            report.missing.append(point)
    return report


def required_line_names(corpus_texts: Iterable[str]) -> list[str]:
    """Derive required points from a corpus: every line name in it."""
    return extract_line_names("\n".join(t for t in corpus_texts if t))


@dataclass
class AnswerQualityReport:
    """Grounding (precision) and coverage (recall) in one report."""

    grounding: Optional[GroundingReport] = None
    coverage: Optional[CoverageReport] = None

    @property
    def grounding_rate(self) -> Optional[float]:
        return None if self.grounding is None else self.grounding.rate

    @property
    def coverage_rate(self) -> Optional[float]:
        return None if self.coverage is None else self.coverage.rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "grounding_rate": self.grounding_rate,
            "coverage_rate": self.coverage_rate,
            "missing": (
                list(self.coverage.missing) if self.coverage else []
            ),
            "ungrounded": (
                [c.text for c in self.grounding.ungrounded]
                if self.grounding
                else []
            ),
            "unverified": (
                [c.text for c in self.grounding.unverified]
                if self.grounding
                else []
            ),
        }


def combined_quality(
    grounding: Optional[GroundingReport],
    coverage: Optional[CoverageReport],
) -> dict[str, Any]:
    """The combined {grounding_rate, coverage_rate, missing, ...} dict."""
    return AnswerQualityReport(
        grounding=grounding, coverage=coverage
    ).to_dict()


def tool_corpus(messages: Iterable[Any]) -> list[str]:
    """The tool-result texts of a run (its grounding corpus)."""
    return [
        m.content
        for m in messages
        if getattr(m, "role", None) == "tool" and getattr(m, "content", None)
    ]


__all__ = [
    "AnswerQualityReport",
    "Claim",
    "CoverageReport",
    "GroundingConfig",
    "GroundingReport",
    "check_coverage",
    "check_grounding",
    "combined_quality",
    "extract_claims",
    "extract_english_line_names",
    "extract_line_names",
    "required_line_names",
    "tool_corpus",
]
