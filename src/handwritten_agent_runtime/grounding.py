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
  results.

A number claim is grounded by a number in the tool results only when
all of these hold:

- **precision** — the tool's number rounds to the claim at the
  precision the claim is written with (half a unit in its last
  digit): "3.11" and "3.1" are roundings of 3.10686, "3.12" is not,
  and "2040" is not a rounding of 2026. Approximations coarser than
  the written digits ("約2000円" for 2040) are not recognised.
- **unit or context** — the tool's number is anchored to the same
  kind of unit ("2500円", "16 minutes"), or sits under a JSON key
  naming that kind (``"fare": 210``), or carries no unit at all (a
  calculator result). Numbers inside dates and clock times
  ("2026-12-01", "10:30") and numbers tied to some other unit
  ("980 m", "4200 USD", "3人") are never evidence.
- **provenance** — the number comes from a successful tool result.
  Error tool messages are not evidence, and a number that merely
  echoes the model's *own arguments* to that call (``calculator
  ("2040")`` returning "2040"; "5 km = ..." echoing ``value=5``) does
  not ground anything. A claim whose only support is such an echo is
  reported as *unverified* — the books do not contradict it, but the
  tool did not vouch for it either.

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

Evidence: :func:`check_grounding` accepts plain strings (no echo
information) or :class:`Evidence` items; :func:`tool_evidence` builds
the latter from a run's messages, pairing each tool result with the
arguments of the call that produced it.

Used three ways: directly (:func:`check_grounding`,
:func:`check_coverage`), inside the runtime
(``run(..., grounding="warn" | "retry", required_points=...)`` — see
:mod:`handwritten_agent_runtime.runtime`), and as harness graders (``grounding_rate`` and
``coverage_rate`` in :mod:`handwritten_agent_runtime.harness`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Union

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

_CORPUS_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Corpus-side context. A number followed (or, for currency, preceded)
# by one of these units is anchored to that claim kind.
_CORPUS_UNITS: list[tuple[str, "re.Pattern[str]"]] = [
    ("fare_jpy", re.compile(r"\s*(?:円|JPY(?![A-Za-z])|yen(?![A-Za-z]))", re.IGNORECASE)),
    ("minutes", re.compile(r"\s*(?:分|min(?:ute)?s?(?![A-Za-z]))", re.IGNORECASE)),
    ("distance", re.compile(r"\s*(?:km|mi|miles?|マイル|㎞)(?![A-Za-z])", re.IGNORECASE)),
]
_CURRENCY_BEFORE_RE = re.compile(r"(?:¥|￥|JPY\s*)$", re.IGNORECASE)
# Any other unit right after a number makes it evidence for nothing.
_OTHER_UNIT_RE = re.compile(
    r"\s?(?:%|°|℃|"
    r"(?:m|cm|mm|kg|g|lb|lbs|oz|ft|inch|inches|C|F|K|h|hr|hrs|hours?|"
    r"s|sec|secs|seconds?|USD|EUR|GBP|CNY|people|persons?|stops?|"
    r"stations?|times?|steps?|items?|days?|weeks?|months?|years?)"
    r"(?![A-Za-z])|[\u30a0-\u30ff\u4e00-\u9fff])"
)
# Dates and clock times: their digits are never quantities.
_DATE_TIME_RE = re.compile(
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{4}年\d{1,2}月(?:\d{1,2}日)?"
    r"|\d{1,2}月\d{1,2}日"
    r"|\d{1,2}:\d{2}(?::\d{2})?"
    r"|\d{1,2}時(?:\d{1,2}分)?"
)
# The JSON-ish key right before a number: "fare": 210, minutes=12
_KEY_BEFORE_RE = re.compile(r"[\"']?([A-Za-z_\u3040-\u9fff]+)[\"']?\s*[:=]\s*$")
_KEY_KINDS: list[tuple[str, tuple[str, ...]]] = [
    ("fare_jpy", ("fare", "price", "cost", "yen", "jpy", "運賃", "料金", "金額")),
    ("minutes", ("minute", "duration", "time", "所要", "分")),
    ("distance", ("distance", "km", "mile", "距離")),
]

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
    # Claims that could not be checked: an English line name with no
    # alias coverage, or a number whose only support is an echo of the
    # model's own tool arguments. Excluded from the rate: unknown is
    # not the same as wrong, and never counted as grounded either.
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


@dataclass
class Evidence:
    """One successful tool result plus the numbers its call was given.

    ``echoed`` holds every number in the call's arguments; a corpus
    number equal to one of them is an echo of the model's own input
    and does not ground a claim (see module docstring).
    """

    text: str
    echoed: set[float] = field(default_factory=set)


EvidenceLike = Union[str, Evidence]


@dataclass
class _CorpusNumber:
    value: float
    kind: str  # a claim kind, "bare" (no unit) or "other" (never evidence)
    echo: bool


def _key_kind(key: str) -> Optional[str]:
    lowered = key.lower()
    for kind, words in _KEY_KINDS:
        if any(word in lowered for word in words):
            return kind
    return None


def _classify(text: str, start: int, end: int) -> str:
    after = text[end:end + 12]
    for kind, pattern in _CORPUS_UNITS:
        if pattern.match(after):
            return kind
    if _CURRENCY_BEFORE_RE.search(text[max(0, start - 5):start]):
        return "fare_jpy"
    if _OTHER_UNIT_RE.match(after):
        return "other"
    key = _KEY_BEFORE_RE.search(text[max(0, start - 40):start])
    if key is not None:
        return _key_kind(key.group(1)) or "bare"
    return "bare"


def _corpus_numbers(evidence: Evidence) -> list[_CorpusNumber]:
    text = evidence.text
    in_dates = [m.span() for m in _DATE_TIME_RE.finditer(text)]
    numbers: list[_CorpusNumber] = []
    for match in _CORPUS_NUMBER_RE.finditer(text):
        start, end = match.span()
        if any(a <= start < b for a, b in in_dates):
            continue  # part of a date or a clock time
        if start > 0 and text[start - 1] in ".":
            continue  # tail of a dotted token (version, IP, decimal)
        value = _parse_number(match.group(0))
        numbers.append(
            _CorpusNumber(
                value=value,
                kind=_classify(text, start, end),
                echo=any(abs(value - e) < 1e-9 for e in evidence.echoed),
            )
        )
    return numbers


def _claim_tolerance(claim_text: str) -> float:
    """Half a unit in the last written digit of the claim's number."""
    match = _CORPUS_NUMBER_RE.search(claim_text)
    digits = match.group(0) if match else ""
    decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
    return 0.5 * 10.0 ** (-decimals) + 1e-9


def _number_verdict(claim: Claim, numbers: list[_CorpusNumber]) -> str:
    """"grounded", "unverified" (echo-only support) or "ungrounded"."""
    tolerance = _claim_tolerance(claim.text)
    value = float(claim.value)
    echo_only = False
    for number in numbers:
        if number.kind not in (claim.kind, "bare"):
            continue
        if abs(value - number.value) <= tolerance:
            if not number.echo:
                return "grounded"
            echo_only = True
    return "unverified" if echo_only else "ungrounded"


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
    corpus_texts: Iterable[EvidenceLike],
    config: Optional[GroundingConfig] = None,
) -> GroundingReport:
    """Check every claim in ``answer`` against the tool-result corpus.

    ``corpus_texts`` items are tool-result strings or :class:`Evidence`
    (use :func:`tool_evidence` to get echo-aware evidence from a run).
    """
    config = config or GroundingConfig()
    evidence = [
        item if isinstance(item, Evidence) else Evidence(str(item))
        for item in corpus_texts
        if item
    ]
    corpus = "\n".join(e.text for e in evidence if e.text)
    numbers = [n for e in evidence for n in _corpus_numbers(e)]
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
            bucket = {
                "grounded": report.grounded,
                "ungrounded": report.ungrounded,
                "unverified": report.unverified,
            }[_number_verdict(claim, numbers)]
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
    """The successful tool-result texts of a run.

    Error tool messages (``is_error``) are excluded: an error text is
    not a fact the tool vouched for.
    """
    return [
        m.content
        for m in messages
        if getattr(m, "role", None) == "tool"
        and getattr(m, "content", None)
        and not getattr(m, "is_error", False)
    ]


def _argument_numbers(value: Any) -> set[float]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, str):
        return {_parse_number(m.group(0)) for m in _CORPUS_NUMBER_RE.finditer(value)}
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        found: set[float] = set()
        for item in value:
            found |= _argument_numbers(item)
        return found
    return set()


def tool_evidence(messages: Iterable[Any]) -> list[Evidence]:
    """The grounding evidence of a run: successful tool results, each
    paired with the numbers in the arguments of the call that produced
    it (see :class:`Evidence`)."""
    messages = list(messages)
    arguments: dict[str, Any] = {}
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            arguments[call.id] = call.arguments
    return [
        Evidence(
            text=m.content,
            echoed=_argument_numbers(arguments.get(m.tool_call_id, {})),
        )
        for m in messages
        if getattr(m, "role", None) == "tool"
        and getattr(m, "content", None)
        and not getattr(m, "is_error", False)
    ]


__all__ = [
    "AnswerQualityReport",
    "Claim",
    "CoverageReport",
    "Evidence",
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
    "tool_evidence",
]
