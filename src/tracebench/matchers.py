"""Deterministic value matching.

This is the layer that keeps the harness cheap. Anything that can be decided
by comparing two values is decided here, for free and reproducibly; the judge
model (tier 2) is reserved for free text, where there is genuinely no
mechanical answer.

A matcher spec in a suite file is either a bare value, which means "exact",
or a mapping carrying a ``matcher`` key::

    item_id: IT-1042                                  # exact
    title:   {matcher: fuzzy, value: slab pour, threshold: 0.6}
    limit:   {matcher: numeric, value: 10, tolerance: 2}
    status:  {matcher: oneof, value: [done, complete]}
    notes:   {matcher: absent}

To match a mapping that itself contains a ``matcher`` key, wrap it
explicitly: ``{matcher: exact, value: {matcher: ...}}``.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any


class _Missing:
    """Sentinel for "this path does not exist", kept distinct from ``None``.

    A tool that passes ``{"notes": null}`` and a tool that omits ``notes``
    entirely are different behaviours, and conflating them hid a real bug
    during development.
    """

    _singleton = None

    def __new__(cls):
        if cls._singleton is None:
            cls._singleton = super().__new__(cls)
        return cls._singleton

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "<missing>"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()


@dataclass(frozen=True)
class MatchResult:
    ok: bool
    detail: str = ""

    def __bool__(self) -> bool:
        return self.ok


class MatcherError(ValueError):
    """Raised for a malformed matcher spec. Always a suite authoring bug."""


# --- path resolution --------------------------------------------------------


def dotted_get(obj: Any, path: str) -> Any:
    """Resolve ``a.b.0.c`` against nested dicts and lists.

    Returns :data:`MISSING` rather than raising, so a missing path is a failed
    assertion with a readable message instead of a crashed run.
    """
    if path in ("", "."):
        return obj
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return MISSING
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            if not (part.lstrip("-").isdigit()):
                return MISSING
            idx = int(part)
            if idx < -len(cur) or idx >= len(cur):
                return MISSING
            cur = cur[idx]
        else:
            return MISSING
    return cur


# --- normalisation ----------------------------------------------------------

_WS = re.compile(r"\s+")


def _norm_text(value: Any, *, casefold: bool = True, collapse_ws: bool = True) -> str:
    s = value if isinstance(value, str) else str(value)
    s = s.strip()
    if collapse_ws:
        s = _WS.sub(" ", s)
    if casefold:
        s = s.casefold()
    return s


def _freeze(value: Any) -> Any:
    """Make a value hashable for set comparison, order-insensitively."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, set)):
        return tuple(sorted((repr(_freeze(v)) for v in value)))
    return value


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


# --- the matchers -----------------------------------------------------------


def _m_exact(actual, spec) -> MatchResult:
    want = spec.get("value", MISSING)
    if isinstance(want, str) and isinstance(actual, str) and spec.get("normalize", True):
        if _norm_text(actual) == _norm_text(want):
            return MatchResult(True)
        return MatchResult(False, f"expected {want!r}, got {actual!r}")
    if actual == want:
        return MatchResult(True)
    return MatchResult(False, f"expected {want!r}, got {actual!r}")


def _m_numeric(actual, spec) -> MatchResult:
    want = spec.get("value")
    if want is None:
        raise MatcherError("numeric matcher needs a 'value'")
    try:
        got = float(actual)
        exp = float(want)
    except (TypeError, ValueError):
        return MatchResult(False, f"expected a number near {want!r}, got {actual!r}")
    tol = spec.get("tolerance")
    rel = spec.get("rel_tolerance")
    if tol is None and rel is None:
        tol = 0.0
    if tol is not None and abs(got - exp) <= float(tol):
        return MatchResult(True)
    if rel is not None and exp != 0 and abs(got - exp) / abs(exp) <= float(rel):
        return MatchResult(True)
    bound = f"+/-{tol}" if tol is not None else f"+/-{float(rel) * 100:g}%"
    return MatchResult(False, f"expected {exp:g} {bound}, got {got:g}")


def _m_fuzzy(actual, spec) -> MatchResult:
    want = spec.get("value")
    if want is None:
        raise MatcherError("fuzzy matcher needs a 'value'")
    if actual is MISSING or actual is None:
        return MatchResult(False, f"expected text like {want!r}, got nothing")
    threshold = float(spec.get("threshold", 0.75))
    a, b = _norm_text(actual), _norm_text(want)
    score = _ratio(a, b)
    # A short expected phrase inside a longer actual string is a match that
    # plain ratio() scores badly, so treat containment as a full hit.
    if b and b in a:
        score = 1.0
    if score >= threshold:
        return MatchResult(True, f"similarity {score:.2f}")
    return MatchResult(
        False, f"similarity {score:.2f} < {threshold:.2f} between {actual!r} and {want!r}"
    )


def _m_regex(actual, spec) -> MatchResult:
    pattern = spec.get("value") or spec.get("pattern")
    if not pattern:
        raise MatcherError("regex matcher needs a 'value'")
    if not isinstance(actual, str):
        return MatchResult(False, f"expected a string to match /{pattern}/, got {actual!r}")
    flags = re.IGNORECASE if spec.get("ignore_case", True) else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        raise MatcherError(f"bad regex {pattern!r}: {exc}") from exc
    if rx.search(actual):
        return MatchResult(True)
    return MatchResult(False, f"{actual!r} does not match /{pattern}/")


def _m_contains(actual, spec) -> MatchResult:
    want = spec.get("value")
    if isinstance(actual, str):
        hay = _norm_text(actual)
        needles = want if isinstance(want, list) else [want]
        missing = [n for n in needles if _norm_text(n) not in hay]
        if missing:
            return MatchResult(False, f"missing {missing!r} from {actual!r}")
        return MatchResult(True)
    if isinstance(actual, (list, tuple, set)):
        frozen = {_freeze(v) for v in actual}
        needles = want if isinstance(want, list) else [want]
        missing = [n for n in needles if _freeze(n) not in frozen]
        if missing:
            return MatchResult(False, f"missing {missing!r} from {list(actual)!r}")
        return MatchResult(True)
    return MatchResult(False, f"cannot look for {want!r} inside {actual!r}")


def _m_set(actual, spec) -> MatchResult:
    want = spec.get("value")
    if not isinstance(want, (list, tuple, set)):
        raise MatcherError("set matcher needs a list 'value'")
    if not isinstance(actual, (list, tuple, set)):
        return MatchResult(False, f"expected a list, got {actual!r}")
    a = {_freeze(v) for v in actual}
    b = {_freeze(v) for v in want}
    if a == b:
        return MatchResult(True)
    extra = [v for v in actual if _freeze(v) not in b]
    lack = [v for v in want if _freeze(v) not in a]
    bits = []
    if lack:
        bits.append(f"missing {lack!r}")
    if extra:
        bits.append(f"unexpected {extra!r}")
    return MatchResult(False, "; ".join(bits))


def _m_subset(actual, spec) -> MatchResult:
    """Every key/value in ``value`` must appear in ``actual``, recursively."""
    want = spec.get("value")
    if not isinstance(want, dict):
        raise MatcherError("subset matcher needs a mapping 'value'")
    if not isinstance(actual, dict):
        return MatchResult(False, f"expected a mapping, got {actual!r}")

    def walk(exp: dict, got: dict, prefix: str) -> str | None:
        for k, v in exp.items():
            where = f"{prefix}{k}"
            if k not in got:
                return f"missing key {where!r}"
            if isinstance(v, dict) and isinstance(got[k], dict):
                bad = walk(v, got[k], where + ".")
                if bad:
                    return bad
            elif got[k] != v:
                return f"{where}: expected {v!r}, got {got[k]!r}"
        return None

    bad = walk(want, actual, "")
    return MatchResult(bad is None, bad or "")


def _m_oneof(actual, spec) -> MatchResult:
    want = spec.get("value")
    if not isinstance(want, (list, tuple, set)):
        raise MatcherError("oneof matcher needs a list 'value'")
    for option in want:
        if actual == option:
            return MatchResult(True)
        if isinstance(option, str) and isinstance(actual, str):
            if _norm_text(actual) == _norm_text(option):
                return MatchResult(True)
    return MatchResult(False, f"expected one of {list(want)!r}, got {actual!r}")


def _m_any(actual, spec) -> MatchResult:
    if actual is MISSING:
        return MatchResult(False, "expected any value, key was absent")
    if spec.get("allow_null", False) is False and actual is None:
        return MatchResult(False, "expected any value, got null")
    return MatchResult(True)


def _m_absent(actual, spec) -> MatchResult:
    if actual is MISSING:
        return MatchResult(True)
    return MatchResult(False, f"expected the key to be absent, got {actual!r}")


_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": (list, tuple),
    "object": dict,
    "null": type(None),
}


def _m_type(actual, spec) -> MatchResult:
    want = spec.get("value")
    if want not in _TYPES:
        raise MatcherError(f"type matcher 'value' must be one of {sorted(_TYPES)}")
    # bool is a subclass of int in Python; keep the JSON distinction honest.
    if want in ("number", "integer") and isinstance(actual, bool):
        return MatchResult(False, f"expected {want}, got a boolean")
    if isinstance(actual, _TYPES[want]):
        return MatchResult(True)
    return MatchResult(False, f"expected {want}, got {type(actual).__name__}")


MATCHERS = {
    "exact": _m_exact,
    "numeric": _m_numeric,
    "fuzzy": _m_fuzzy,
    "regex": _m_regex,
    "contains": _m_contains,
    "set": _m_set,
    "subset": _m_subset,
    "oneof": _m_oneof,
    "any": _m_any,
    "absent": _m_absent,
    "type": _m_type,
}


# Options each matcher understands, beyond "matcher" itself. Validated so that
# a mistyped option is an error rather than a silently ignored assertion --
# the same rule the suite loader applies to everything else.
SPEC_KEYS: dict[str, set[str]] = {
    "exact": {"value", "normalize"},
    "numeric": {"value", "tolerance", "rel_tolerance"},
    "fuzzy": {"value", "threshold"},
    "regex": {"value", "pattern", "ignore_case"},
    "contains": {"value"},
    "set": {"value"},
    "subset": {"value"},
    "oneof": {"value"},
    "any": {"allow_null"},
    "absent": set(),
    "type": {"value"},
}


def is_spec(value: Any) -> bool:
    """Whether a YAML value is an explicit matcher spec."""
    return isinstance(value, dict) and "matcher" in value


def normalise_spec(value: Any) -> dict:
    """Turn a bare value into an explicit ``exact`` spec."""
    if is_spec(value):
        spec = dict(value)
        name = spec.get("matcher")
        if name not in MATCHERS:
            raise MatcherError(
                f"unknown matcher {name!r}; expected one of {sorted(MATCHERS)}"
            )
        unknown = sorted(set(spec) - SPEC_KEYS[name] - {"matcher"})
        if unknown:
            allowed = sorted(SPEC_KEYS[name]) or "none"
            raise MatcherError(
                f"matcher {name!r} does not take {unknown}; it takes {allowed}"
            )
        return spec
    return {"matcher": "exact", "value": value}


def match(actual: Any, spec: Any) -> MatchResult:
    """Apply ``spec`` to ``actual``."""
    s = normalise_spec(spec)
    fn = MATCHERS[s["matcher"]]
    # Only 'absent' and 'any' are meaningful against a missing key; for every
    # other matcher a missing key is a clear, well-worded failure.
    if actual is MISSING and s["matcher"] not in ("absent", "any"):
        return MatchResult(False, f"key is absent, expected {s.get('value')!r}")
    return fn(actual, s)
