"""Grounding checks: verify an answer's claims against tool results.

A small model that called its tools correctly can still *summarize*
them wrongly — inventing a fact or a number no tool produced. A
grounding check attacks exactly that class of error: it extracts the
verifiable claims from the final answer and checks each one against
the successful tool results of the same run.

This module is the domain-free engine. What counts as a claim comes
from a :class:`Vocabulary`:

- **quantity kinds** (:class:`QuantityKind`) — numbers tied to a unit
  ("2,500 JPY", "16 minutes", "3.11 mi"). Each unit is its own kind,
  so "5 km" is never grounded by "5 mi". Bare numbers are *not*
  claims: models legitimately restate the question's own numbers,
  which never appear in tool results.
- **name kinds** (:class:`NameKind`) — named entities with their own
  extraction and verification rules (for example rail-line names,
  see :mod:`handwritten_agent_runtime.grounding_rail`).

:data:`GENERIC` — the default — has quantity kinds for common
currencies, durations, distances and masses, with English and
Japanese unit spellings, and no name kinds. Domain vocabularies are
plugins: build a :class:`Vocabulary` and pass it in
:class:`GroundingConfig`.

A quantity claim is grounded by a number in the tool results only when
all of these hold:

- **precision** — the tool's number rounds to the claim at the
  precision the claim is written with (half a unit in its last
  digit): "3.11" and "3.1" are roundings of 3.10686, "3.12" is not,
  and "2040" is not a rounding of 2026. Approximations coarser than
  the written digits ("about 2000" for 2040) are not recognised.
- **unit** — the tool's number carries the same unit ("2500円",
  "16 minutes"), sits under a JSON key naming that kind
  (``"price_jpy": 210``), or carries no unit at all (a calculator
  result). Numbers inside dates and clock times ("2026-12-01",
  "10:30") and numbers tied to any other unit ("980 m", "3人") are
  never evidence.
- **provenance** — the number comes from a successful tool result.
  Error tool messages are not evidence. A number that merely echoes
  the model's *own arguments* to that call (``calculator("2040")``
  returning "2040") does not ground anything, and neither does a
  unit-less number *computed* from inputs nobody supplied: when a
  call's arguments contain numbers (``calculator("2000+40")``), its
  unit-less result grounds a claim only if every one of those input
  numbers appears in another tool result or in a user message. A
  calculator vouches for arithmetic, not for premises. Claims whose
  only support fails provenance are reported as *unverified* — the
  books do not contradict them, but no tool vouched for them either.

What the unit rule cannot do: a unit-less result carries no unit, so
``calculator("2000+40")`` -> "2040" is accepted as support for
"2040 JPY" whenever 2000 and 40 are themselves known; the check
cannot tell yen from minutes in a bare number. Nor can it notice that
a tool itself returned wrong data, or catch *relational* errors (a
real name attached to the wrong item). It catches claims that do not
appear in the books, nothing more.

Grounding is the *precision* side of answer quality. The recall twin
lives in the same module: :func:`check_coverage` takes required points
(named by the caller, or derived from the tool results) and reports
which of them the answer failed to mention. A model can satisfy
grounding by *deleting* the items it cannot get right; coverage is
what catches that. :func:`combined_quality` merges both.

Used three ways: directly (:func:`check_grounding`,
:func:`check_coverage`), inside the runtime
(``run(..., grounding="warn" | "retry", required_points=...)``), and
as harness graders (``grounding_rate`` and ``coverage_rate`` in
:mod:`handwritten_agent_runtime.harness`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Union

_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_NUMBER_RE = re.compile(_NUMBER)

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantityKind:
    """One unit a number can be tied to.

    ``claim_after``/``claim_before`` are regex alternations for the
    unit after/before a number *in the answer*; ``corpus_after``/
    ``corpus_before`` the same *in tool results* (default: the claim
    patterns). ``key_words``: a number under a JSON-ish key containing
    one of these words (``"price_jpy": 210``) is anchored to this kind.
    ``family`` groups kinds that a generic key can vouch for together
    (see :attr:`Vocabulary.family_keys`).
    """

    name: str
    claim_after: str = ""
    claim_before: str = ""
    corpus_after: Optional[str] = None
    corpus_before: Optional[str] = None
    key_words: tuple[str, ...] = ()
    family: str = ""

    def claim_patterns(self) -> list[re.Pattern[str]]:
        patterns = []
        if self.claim_after:
            patterns.append(
                re.compile(
                    rf"({_NUMBER})\s*(?:{self.claim_after})(?![A-Za-z])",
                    re.IGNORECASE,
                )
            )
        if self.claim_before:
            patterns.append(
                re.compile(
                    rf"(?<![A-Za-z])(?:{self.claim_before})\s*({_NUMBER})",
                    re.IGNORECASE,
                )
            )
        return patterns

    def corpus_after_re(self) -> Optional[re.Pattern[str]]:
        units = self.corpus_after if self.corpus_after is not None else self.claim_after
        if not units:
            return None
        return re.compile(rf"\s*(?:{units})(?![A-Za-z])", re.IGNORECASE)

    def corpus_before_re(self) -> Optional[re.Pattern[str]]:
        units = (
            self.corpus_before if self.corpus_before is not None else self.claim_before
        )
        if not units:
            return None
        return re.compile(rf"(?<![A-Za-z])(?:{units})\s*$", re.IGNORECASE)


# verify(name, corpus, aliases) -> "grounded" | "ungrounded" | "unverified"
NameVerifier = Callable[[str, str, Mapping[str, str]], str]


def verify_verbatim(name: str, corpus: str, aliases: Mapping[str, str]) -> str:
    """Grounded when the name appears verbatim in the tool results."""
    return "grounded" if name in corpus else "ungrounded"


@dataclass(frozen=True)
class NameKind:
    """A kind of named entity (a product, a place, a rail line, ...).

    ``extract`` finds the names in a text. ``verify`` judges one name
    against the joined tool results (default: verbatim presence).
    ``covers(point, answer_names)``, if given, decides whether a
    required point counts as mentioned when the answer names it in a
    variant form (used by :func:`check_coverage`).
    """

    name: str
    extract: Callable[[str], list[str]]
    verify: NameVerifier = verify_verbatim
    covers: Optional[Callable[[str, list[str]], bool]] = None


@dataclass(frozen=True)
class Vocabulary:
    """What the grounding check treats as a claim.

    ``family_keys`` maps a family to generic key words: a number under
    a key such as ``"fare"`` or ``"price"`` names no unit, but it does
    say "money", so it can ground a claim of any kind in the money
    family (any currency) and nothing else.
    """

    name: str
    quantities: tuple[QuantityKind, ...] = ()
    names: tuple[NameKind, ...] = ()
    family_keys: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def kinds(self) -> list[str]:
        return [k.name for k in self.names] + [q.name for q in self.quantities]

    def extended(
        self,
        name: str,
        quantities: Iterable[QuantityKind] = (),
        names: Iterable[NameKind] = (),
    ) -> "Vocabulary":
        """This vocabulary plus more kinds, under a new name."""
        return Vocabulary(
            name=name,
            quantities=self.quantities + tuple(quantities),
            names=self.names + tuple(names),
            family_keys=self.family_keys,
        )

    def family_of(self, kind: str) -> str:
        for quantity in self.quantities:
            if quantity.name == kind:
                return quantity.family
        return ""


GENERIC = Vocabulary(
    name="generic",
    quantities=(
        QuantityKind(
            "jpy",
            claim_after=r"円|JPY|yen",
            claim_before=r"JPY|¥|￥",
            key_words=("jpy", "yen", "円"),
            family="money",
        ),
        QuantityKind(
            "usd",
            claim_after=r"USD|dollars?",
            claim_before=r"USD|US\$|\$",
            key_words=("usd", "dollar"),
            family="money",
        ),
        QuantityKind(
            "eur",
            claim_after=r"EUR|euros?",
            claim_before=r"EUR|€",
            key_words=("eur",),
            family="money",
        ),
        QuantityKind(
            "gbp", claim_after=r"GBP", claim_before=r"GBP|£", key_words=("gbp",),
            family="money",
        ),
        QuantityKind(
            "minutes",
            claim_after=r"分|minutes?|mins?",
            key_words=("minute", "分"),
            family="duration",
        ),
        QuantityKind(
            "hours", claim_after=r"時間|hours?|hrs?", key_words=("hour",),
            family="duration",
        ),
        QuantityKind(
            "km",
            claim_after=r"km|㎞|kilometers?|kilometres?",
            key_words=("km", "kilomet"),
            family="distance",
        ),
        QuantityKind(
            "mi", claim_after=r"miles?|mi|マイル", key_words=("mile",),
            family="distance",
        ),
        QuantityKind("kg", claim_after=r"kg|kilograms?", key_words=("kg",)),
        QuantityKind("lb", claim_after=r"lbs?", key_words=("lb",)),
    ),
    family_keys=(
        ("money", ("fare", "price", "cost", "amount", "運賃", "料金", "金額")),
        ("duration", ("duration", "所要")),
        ("distance", ("distance", "距離")),
    ),
)

# Any other unit right after a number makes it evidence for nothing.
_OTHER_UNIT_RE = re.compile(
    r"\s?(?:%|°|℃|"
    r"(?:m|cm|mm|g|oz|ft|inch|inches|C|F|K|h|"
    r"s|sec|secs|seconds?|CNY|people|persons?|stops?|"
    r"stations?|times?|steps?|items?|days?|weeks?|months?|years?)"
    r"(?![A-Za-z])|[゠-ヿ一-鿿])"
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
_KEY_BEFORE_RE = re.compile(r"[\"']?([A-Za-z_぀-鿿]+)[\"']?\s*[:=]\s*$")


@dataclass
class GroundingConfig:
    """The vocabulary to check against, which of its kinds to check,
    and aliases for name kinds that verify through them.

    ``kinds=None`` checks every kind of the vocabulary.
    """

    vocabulary: Vocabulary = GENERIC
    kinds: Optional[frozenset[str]] = None
    aliases: dict[str, str] = field(default_factory=dict)

    def enabled(self, kind: str) -> bool:
        return self.kinds is None or kind in self.kinds


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------


@dataclass
class Claim:
    kind: str  # a NameKind or QuantityKind name
    text: str  # as it appeared in the answer
    value: Any  # str for names, float for quantities

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "value": self.value}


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

    for name_kind in config.vocabulary.names:
        if config.enabled(name_kind.name):
            for name in name_kind.extract(text or ""):
                add(name_kind.name, name, name)
    for quantity in config.vocabulary.quantities:
        if not config.enabled(quantity.name):
            continue
        for pattern in quantity.claim_patterns():
            for match in pattern.finditer(text or ""):
                add(quantity.name, match.group(0), _parse_number(match.group(1)))
    return claims


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@dataclass
class GroundingReport:
    claims: list[Claim] = field(default_factory=list)
    grounded: list[Claim] = field(default_factory=list)
    ungrounded: list[Claim] = field(default_factory=list)
    # Claims that could not be checked: a name the vocabulary cannot
    # verify (for example no alias coverage), or a number whose only
    # support fails provenance. Excluded from the rate: unknown is not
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


@dataclass
class Evidence:
    """One successful tool result plus the numbers its call was given.

    ``echoed`` holds every number in the call's arguments: a result
    number equal to one of them is an echo of the model's own input,
    and a unit-less result computed from them is only as good as they
    are (see the module docstring).
    """

    text: str
    echoed: set[float] = field(default_factory=set)


EvidenceLike = Union[str, Evidence]


@dataclass
class _CorpusNumber:
    value: float
    # a quantity kind, "family:<f>" (a generic key such as "price"),
    # "bare" (no unit) or "other" (never evidence)
    kind: str
    source: int  # index of the Evidence it came from


def _classify(text: str, start: int, end: int, vocabulary: Vocabulary) -> str:
    after = text[end:end + 16]
    before = text[max(0, start - 6):start]
    for quantity in vocabulary.quantities:
        pattern = quantity.corpus_after_re()
        if pattern is not None and pattern.match(after):
            return quantity.name
    for quantity in vocabulary.quantities:
        pattern = quantity.corpus_before_re()
        if pattern is not None and pattern.search(before):
            return quantity.name
    if _OTHER_UNIT_RE.match(after):
        return "other"
    key = _KEY_BEFORE_RE.search(text[max(0, start - 40):start])
    if key is not None:
        lowered = key.group(1).lower()
        for quantity in vocabulary.quantities:
            if any(word in lowered for word in quantity.key_words):
                return quantity.name
        for family, words in vocabulary.family_keys:
            if any(word in lowered for word in words):
                return "family:" + family
    return "bare"


def _numbers_in(text: str) -> list[tuple[float, int, int]]:
    """(value, start, end) of every quantity-like number in ``text``,
    skipping dates, clock times and dotted tokens."""
    in_dates = [m.span() for m in _DATE_TIME_RE.finditer(text)]
    found = []
    for match in _NUMBER_RE.finditer(text):
        start, end = match.span()
        if any(a <= start < b for a, b in in_dates):
            continue  # part of a date or a clock time
        if start > 0 and text[start - 1] == ".":
            continue  # tail of a dotted token (version, IP, decimal)
        found.append((_parse_number(match.group(0)), start, end))
    return found


def _claim_tolerance(claim_text: str) -> float:
    """Half a unit in the last written digit of the claim's number."""
    match = _NUMBER_RE.search(claim_text)
    digits = match.group(0) if match else ""
    decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
    return 0.5 * 10.0 ** (-decimals) + 1e-9


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


class _Books:
    """The numbers of a run's evidence, with what provenance needs."""

    def __init__(
        self, evidence: list[Evidence], given: list[str], vocabulary: Vocabulary
    ) -> None:
        self.vocabulary = vocabulary
        self.evidence = evidence
        self.numbers: list[_CorpusNumber] = []
        for index, item in enumerate(evidence):
            for value, start, end in _numbers_in(item.text):
                self.numbers.append(
                    _CorpusNumber(value, _classify(item.text, start, end, vocabulary), index)
                )
        self.given = [value for text in given for value, _, _ in _numbers_in(text)]

    def _known(self, value: float, exclude: int) -> bool:
        """Is ``value`` supplied by a user message or another result?"""
        if any(_close(value, g) for g in self.given):
            return True
        return any(
            _close(value, n.value) and n.source != exclude and n.kind != "other"
            for n in self.numbers
        )

    def verdict(self, claim: Claim) -> str:
        """"grounded", "unverified" (provenance fails) or "ungrounded"."""
        tolerance = _claim_tolerance(claim.text)
        value = float(claim.value)
        family = self.vocabulary.family_of(claim.kind)
        accepted = {claim.kind, "bare"} | ({"family:" + family} if family else set())
        weak = False
        for number in self.numbers:
            if number.kind not in accepted:
                continue
            if abs(value - number.value) > tolerance:
                continue
            inputs = self.evidence[number.source].echoed
            if any(_close(number.value, e) for e in inputs):
                weak = True  # an echo of the model's own argument
                continue
            if number.kind == "bare" and not all(
                self._known(i, number.source) for i in inputs
            ):
                weak = True  # computed from numbers nobody supplied
                continue
            return "grounded"
        return "unverified" if weak else "ungrounded"


def check_grounding(
    answer: Optional[str],
    corpus_texts: Iterable[EvidenceLike],
    config: Optional[GroundingConfig] = None,
    given: Iterable[str] = (),
) -> GroundingReport:
    """Check every claim in ``answer`` against the tool-result corpus.

    ``corpus_texts`` items are tool-result strings or :class:`Evidence`
    (use :func:`tool_evidence` to get echo-aware evidence from a run).
    ``given`` are texts whose numbers count as known inputs for
    provenance (the run's user messages, see :func:`user_texts`); they
    are never evidence for a claim on their own.
    """
    config = config or GroundingConfig()
    evidence = [
        item if isinstance(item, Evidence) else Evidence(str(item))
        for item in corpus_texts
        if item
    ]
    corpus = "\n".join(e.text for e in evidence if e.text)
    books = _Books(evidence, [t for t in given if t], config.vocabulary)
    name_kinds = {k.name: k for k in config.vocabulary.names}
    report = GroundingReport()
    buckets = {
        "grounded": report.grounded,
        "ungrounded": report.ungrounded,
        "unverified": report.unverified,
    }
    for claim in extract_claims(answer or "", config):
        report.claims.append(claim)
        name_kind = name_kinds.get(claim.kind)
        if name_kind is not None:
            verdict = name_kind.verify(str(claim.value), corpus, config.aliases)
        else:
            verdict = books.verdict(claim)
        buckets[verdict].append(claim)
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


def check_coverage(
    answer: Optional[str],
    required_points: Iterable[str],
    vocabulary: Vocabulary = GENERIC,
) -> CoverageReport:
    """Check which ``required_points`` appear in ``answer``.

    A point is present when it appears verbatim (ASCII points
    case-insensitively), or when a name kind of ``vocabulary`` says
    the answer names it in a variant form.
    """
    report = CoverageReport()
    answer_text = answer or ""
    answer_names = {
        kind.name: kind.extract(answer_text)
        for kind in vocabulary.names
        if kind.covers is not None
    }
    seen: set[str] = set()
    for point in required_points:
        point = str(point)
        if point in seen:
            continue
        seen.add(point)
        report.required.append(point)
        present = (
            not point
            or point in answer_text
            or (point.isascii() and point.lower() in answer_text.lower())
            or any(
                kind.covers is not None and kind.covers(point, answer_names[kind.name])
                for kind in vocabulary.names
            )
        )
        (report.present if present else report.missing).append(point)
    return report


def required_names(
    corpus_texts: Iterable[str], vocabulary: Vocabulary = GENERIC
) -> list[str]:
    """Required points derived from tool results: every name that the
    vocabulary's name kinds find in them, in order, de-duplicated."""
    text = "\n".join(t for t in corpus_texts if t)
    names: list[str] = []
    for kind in vocabulary.names:
        for name in kind.extract(text):
            if name not in names:
                names.append(name)
    return names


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


# ---------------------------------------------------------------------------
# Evidence from a run's messages
# ---------------------------------------------------------------------------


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


def user_texts(messages: Iterable[Any]) -> list[str]:
    """The user messages of a run (the ``given`` of :func:`check_grounding`)."""
    return [
        m.content
        for m in messages
        if getattr(m, "role", None) == "user" and getattr(m, "content", None)
    ]


def _argument_numbers(value: Any) -> set[float]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, str):
        return {value for value, _, _ in _numbers_in(value)}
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
    "GENERIC",
    "AnswerQualityReport",
    "Claim",
    "CoverageReport",
    "Evidence",
    "GroundingConfig",
    "GroundingReport",
    "NameKind",
    "QuantityKind",
    "Vocabulary",
    "check_coverage",
    "check_grounding",
    "combined_quality",
    "extract_claims",
    "required_names",
    "tool_corpus",
    "tool_evidence",
    "user_texts",
    "verify_verbatim",
]
