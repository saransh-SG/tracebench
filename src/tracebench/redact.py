"""Scrubbing, applied before anything from production touches the disk.

Fixtures captured from real traffic are the most valuable eval cases there
are and the most dangerous thing to commit. Redaction runs at the point of
*capture*, not at the point of commit, because a secret that reaches the disk
has already leaked -- it is in the file, in the editor's undo history and
probably in a backup.

The rules are conservative by construction: card numbers are Luhn-checked
before being called card numbers, so an order id made of digits survives
intact. Every substitution is counted and reported, so an engineer can see
what was touched instead of trusting that something was.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Order matters: the most specific patterns run first, so that an API key is
# not first mangled by the generic long-digit rule.
DEFAULT_RULES: list[tuple[str, str]] = [
    ("api_key", r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ("aws_key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
    ("bearer", r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}\b"),
    ("email", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ("ipv4", r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ("phone", r"(?<![\w.])(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,4}\)[\s\-]?)?\d{5}[\s\-]?\d{5}(?![\w.])"),
    ("phone_intl", r"(?<![\w.])\+\d{1,3}[\s\-]?\d{3}[\s\-]?\d{3}[\s\-]?\d{4}(?![\w.])"),
]

# Applied only where a Luhn check passes, so real-looking digit strings that
# are not payment cards are left alone.
_CARD = re.compile(r"(?<![\w.])(?:\d[ \-]?){13,19}(?![\w.])")


def _luhn(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class RedactionReport:
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def bump(self, kind: str, n: int = 1) -> None:
        if n:
            self.counts[kind] = self.counts.get(kind, 0) + n

    def summary(self) -> str:
        if not self.counts:
            return "nothing redacted"
        bits = ", ".join(f"{k}:{v}" for k, v in sorted(self.counts.items()))
        return f"{self.total} redaction(s) -- {bits}"


class Redactor:
    """Applies redaction rules to strings and to nested JSON-ish structures."""

    def __init__(
        self,
        rules: list[tuple[str, str]] | None = None,
        *,
        redact_cards: bool = True,
        allow: list[str] | None = None,
    ):
        self.rules = [(name, re.compile(pattern)) for name, pattern in (rules or DEFAULT_RULES)]
        self.redact_cards = redact_cards
        self.allow = [re.compile(a) for a in (allow or [])]

    def _allowed(self, value: str) -> bool:
        return any(a.search(value) for a in self.allow)

    def text(self, value: str, report: RedactionReport | None = None) -> str:
        report = report if report is not None else RedactionReport()
        if not value:
            return value
        out = value
        for name, rx in self.rules:
            def _sub(m: re.Match) -> str:
                if self._allowed(m.group(0)):
                    return m.group(0)
                report.bump(name)
                return f"[redacted:{name}]"

            out = rx.sub(_sub, out)
        if self.redact_cards:
            def _card(m: re.Match) -> str:
                raw = m.group(0)
                if self._allowed(raw) or not _luhn(raw):
                    return raw
                report.bump("card")
                return "[redacted:card]"

            out = _CARD.sub(_card, out)
        return out

    def value(self, obj: Any, report: RedactionReport | None = None) -> Any:
        """Walk a JSON-ish structure, redacting every string inside it."""
        report = report if report is not None else RedactionReport()
        if isinstance(obj, str):
            return self.text(obj, report)
        if isinstance(obj, dict):
            return {k: self.value(v, report) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.value(v, report) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self.value(v, report) for v in obj)
        return obj

    def scrub(self, obj: Any) -> tuple[Any, RedactionReport]:
        report = RedactionReport()
        return self.value(obj, report), report
