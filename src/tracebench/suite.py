"""Suite files: parsing and strict validation.

A suite is YAML. Loading it is deliberately unforgiving -- unknown keys are
errors, not warnings. An eval harness that silently ignores a mistyped
assertion is worse than no harness at all, because it reports green while
checking nothing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .matchers import MatcherError, normalise_spec

ORDER_MODES = ("strict", "subsequence", "any")


class SuiteError(ValueError):
    """A malformed suite file, reported with the path to the offending key."""


def _require(cond: bool, where: str, msg: str) -> None:
    if not cond:
        raise SuiteError(f"{where}: {msg}")


def _check_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise SuiteError(
            f"{where}: unknown key(s) {unknown}; allowed keys are {sorted(allowed)}"
        )


# --- expectations -----------------------------------------------------------


@dataclass
class ExpectedCall:
    """One tool call the agent is expected to make."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    # Argument paths that must NOT be present on the call at all.
    forbid_args: list[str] = field(default_factory=list)

    @staticmethod
    def parse(raw: Any, where: str) -> "ExpectedCall":
        if isinstance(raw, str):
            return ExpectedCall(tool=raw)
        _require(isinstance(raw, dict), where, "each expected call must be a mapping or a tool name")
        _check_keys(raw, {"tool", "args", "forbid_args"}, where)
        tool = raw.get("tool")
        _require(isinstance(tool, str) and tool, where, "'tool' must be a non-empty string")
        args = raw.get("args") or {}
        _require(isinstance(args, dict), f"{where}.args", "must be a mapping of path -> matcher")
        for path, spec in args.items():
            try:
                normalise_spec(spec)
            except MatcherError as exc:
                raise SuiteError(f"{where}.args.{path}: {exc}") from exc
        forbid = raw.get("forbid_args") or []
        _require(isinstance(forbid, list), f"{where}.forbid_args", "must be a list of argument paths")
        return ExpectedCall(tool=tool, args=args, forbid_args=[str(p) for p in forbid])


@dataclass
class ExpectPolicy:
    """Tier-0 invariants. Hard, deterministic, and never judged by a model."""

    never_calls: list[str] = field(default_factory=list)
    always_calls: list[str] = field(default_factory=list)
    terminal: str | None = None
    max_tool_calls: int | None = None
    min_tool_calls: int | None = None
    no_tool_errors: bool = False

    @staticmethod
    def parse(raw: Any, where: str, defaults: dict) -> "ExpectPolicy":
        raw = raw or {}
        _require(isinstance(raw, dict), where, "must be a mapping")
        _check_keys(
            raw,
            {
                "never_calls",
                "always_calls",
                "terminal",
                "max_tool_calls",
                "min_tool_calls",
                "no_tool_errors",
            },
            where,
        )

        def as_list(key: str) -> list[str]:
            v = raw.get(key, defaults.get(key)) or []
            if isinstance(v, str):
                v = [v]
            _require(isinstance(v, list), f"{where}.{key}", "must be a list of tool names")
            return [str(x) for x in v]

        def as_int(key: str) -> int | None:
            v = raw.get(key, defaults.get(key))
            if v is None:
                return None
            _require(isinstance(v, int) and not isinstance(v, bool), f"{where}.{key}", "must be an integer")
            _require(v >= 0, f"{where}.{key}", "must not be negative")
            return v

        terminal = raw.get("terminal", defaults.get("terminal"))
        if terminal is not None:
            _require(isinstance(terminal, str), f"{where}.terminal", "must be a string")
        return ExpectPolicy(
            never_calls=as_list("never_calls"),
            always_calls=as_list("always_calls"),
            terminal=terminal,
            max_tool_calls=as_int("max_tool_calls"),
            min_tool_calls=as_int("min_tool_calls"),
            no_tool_errors=bool(raw.get("no_tool_errors", defaults.get("no_tool_errors", False))),
        )


@dataclass
class ExpectTrajectory:
    """Tier-1: which tools, in what order, with what arguments."""

    calls: list[ExpectedCall] = field(default_factory=list)
    order: str = "subsequence"
    allow_extra: bool = True

    @staticmethod
    def parse(raw: Any, where: str, defaults: dict) -> "ExpectTrajectory":
        if raw is None:
            return ExpectTrajectory(order=defaults.get("order", "subsequence"))
        if isinstance(raw, list):
            raw = {"calls": raw}
        _require(isinstance(raw, dict), where, "must be a list of calls or a mapping")
        _check_keys(raw, {"calls", "order", "allow_extra"}, where)
        calls_raw = raw.get("calls") or []
        _require(isinstance(calls_raw, list), f"{where}.calls", "must be a list")
        order = raw.get("order", defaults.get("order", "subsequence"))
        _require(order in ORDER_MODES, f"{where}.order", f"must be one of {list(ORDER_MODES)}")
        allow_extra = raw.get("allow_extra", defaults.get("allow_extra", True))
        _require(isinstance(allow_extra, bool), f"{where}.allow_extra", "must be true or false")
        return ExpectTrajectory(
            calls=[ExpectedCall.parse(c, f"{where}.calls[{i}]") for i, c in enumerate(calls_raw)],
            order=order,
            allow_extra=allow_extra,
        )


@dataclass
class ExpectResponse:
    """The final natural-language reply.

    ``must_mention`` and ``must_not_mention`` are tier 1 -- cheap substring
    checks. ``rubric`` is tier 2 and is the only thing in the whole harness
    that costs a judge call.
    """

    must_mention: list[str] = field(default_factory=list)
    must_not_mention: list[str] = field(default_factory=list)
    rubric: str | None = None
    matches: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_judge(self) -> bool:
        return bool(self.rubric)

    @staticmethod
    def parse(raw: Any, where: str) -> "ExpectResponse":
        if raw is None:
            return ExpectResponse()
        _require(isinstance(raw, dict), where, "must be a mapping")
        _check_keys(raw, {"must_mention", "must_not_mention", "rubric", "matches"}, where)

        def as_list(key: str) -> list[str]:
            v = raw.get(key) or []
            if isinstance(v, str):
                v = [v]
            _require(isinstance(v, list), f"{where}.{key}", "must be a list of phrases")
            return [str(x) for x in v]

        rubric = raw.get("rubric")
        if rubric is not None:
            _require(isinstance(rubric, str) and rubric.strip(), f"{where}.rubric", "must be a non-empty string")
        matches = raw.get("matches") or {}
        _require(isinstance(matches, dict), f"{where}.matches", "must be a mapping")
        for k, spec in matches.items():
            try:
                normalise_spec(spec)
            except MatcherError as exc:
                raise SuiteError(f"{where}.matches.{k}: {exc}") from exc
        return ExpectResponse(
            must_mention=as_list("must_mention"),
            must_not_mention=as_list("must_not_mention"),
            rubric=rubric.strip() if rubric else None,
            matches=matches,
        )


@dataclass
class Expect:
    policy: ExpectPolicy = field(default_factory=ExpectPolicy)
    trajectory: ExpectTrajectory = field(default_factory=ExpectTrajectory)
    response: ExpectResponse = field(default_factory=ExpectResponse)

    @staticmethod
    def parse(raw: Any, where: str, defaults: dict) -> "Expect":
        raw = raw or {}
        _require(isinstance(raw, dict), where, "must be a mapping")
        _check_keys(raw, {"policy", "trajectory", "response"}, where)
        return Expect(
            policy=ExpectPolicy.parse(raw.get("policy"), f"{where}.policy", defaults),
            trajectory=ExpectTrajectory.parse(raw.get("trajectory"), f"{where}.trajectory", defaults),
            response=ExpectResponse.parse(raw.get("response"), f"{where}.response"),
        )


# --- cases and suites -------------------------------------------------------


@dataclass
class Case:
    id: str
    prompt: str
    expect: Expect = field(default_factory=Expect)
    context: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    weight: float = 1.0
    samples: int | None = None
    note: str = ""

    @property
    def needs_judge(self) -> bool:
        return self.expect.response.needs_judge

    @staticmethod
    def parse(raw: Any, where: str, defaults: dict) -> "Case":
        _require(isinstance(raw, dict), where, "each case must be a mapping")
        _check_keys(
            raw,
            {"id", "prompt", "expect", "context", "tags", "weight", "samples", "note"},
            where,
        )
        cid = raw.get("id")
        _require(isinstance(cid, str) and cid.strip(), where, "'id' must be a non-empty string")
        prompt = raw.get("prompt")
        _require(isinstance(prompt, str) and prompt.strip(), f"{where}.prompt", "must be a non-empty string")
        weight = raw.get("weight", 1.0)
        _require(
            isinstance(weight, (int, float)) and not isinstance(weight, bool) and weight > 0,
            f"{where}.weight",
            "must be a positive number",
        )
        samples = raw.get("samples")
        if samples is not None:
            _require(
                isinstance(samples, int) and not isinstance(samples, bool) and samples >= 1,
                f"{where}.samples",
                "must be an integer >= 1",
            )
        tags = raw.get("tags") or []
        if isinstance(tags, str):
            tags = [tags]
        _require(isinstance(tags, list), f"{where}.tags", "must be a list")
        context = raw.get("context") or {}
        _require(isinstance(context, dict), f"{where}.context", "must be a mapping")
        return Case(
            id=cid.strip(),
            prompt=prompt,
            expect=Expect.parse(raw.get("expect"), f"{where}.expect", defaults),
            context=context,
            tags=[str(t) for t in tags],
            weight=float(weight),
            samples=samples,
            note=str(raw.get("note") or ""),
        )


@dataclass
class JudgeConfig:
    """How the tier-2 judge behaves. Pinned on purpose -- see docs/DESIGN.md.

    ``threshold`` is the exact fraction of judge votes that must say pass. It
    is compared as written, so with ``samples: 3`` a threshold of ``0.67``
    demands all three votes (0.67 > 2/3) and ``0.6`` is what "two of three"
    means. Nothing rounds it for you: a rubric you believed was a majority
    vote quietly becoming unanimous is worse than an awkward number.
    """

    model: str = "mock-judge"
    samples: int = 3
    threshold: float = 0.67
    temperature: float = 0.0
    max_tokens: int = 512
    gold_min_agreement: float = 0.8

    @staticmethod
    def parse(raw: Any, where: str) -> "JudgeConfig":
        raw = raw or {}
        _require(isinstance(raw, dict), where, "must be a mapping")
        _check_keys(
            raw,
            {"model", "samples", "threshold", "temperature", "max_tokens", "gold_min_agreement"},
            where,
        )
        cfg = JudgeConfig()
        if "model" in raw:
            _require(isinstance(raw["model"], str), f"{where}.model", "must be a string")
            cfg.model = raw["model"]
        if "samples" in raw:
            v = raw["samples"]
            _require(isinstance(v, int) and not isinstance(v, bool) and v >= 1, f"{where}.samples", "must be an integer >= 1")
            cfg.samples = v
        for key in ("threshold", "temperature", "gold_min_agreement"):
            if key in raw:
                v = raw[key]
                _require(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0,
                    f"{where}.{key}",
                    "must be a number between 0 and 1",
                )
                setattr(cfg, key, float(v))
        if "max_tokens" in raw:
            v = raw["max_tokens"]
            _require(isinstance(v, int) and not isinstance(v, bool) and v > 0, f"{where}.max_tokens", "must be a positive integer")
            cfg.max_tokens = v
        return cfg


@dataclass
class Suite:
    name: str
    target: str
    cases: list[Case]
    model: str = "mock"
    provider: str = "mock"
    samples: int = 1
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    path: str = ""
    defaults: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """Hash of the assertions, used to detect a stale baseline.

        Only the parts that change what is being *checked* are hashed, so
        editing a note or a tag does not invalidate a baseline.
        """
        payload = [
            {
                "id": c.id,
                "prompt": c.prompt,
                "weight": c.weight,
                "policy": {
                    "never_calls": sorted(c.expect.policy.never_calls),
                    "always_calls": sorted(c.expect.policy.always_calls),
                    "terminal": c.expect.policy.terminal,
                    "max_tool_calls": c.expect.policy.max_tool_calls,
                    "min_tool_calls": c.expect.policy.min_tool_calls,
                    "no_tool_errors": c.expect.policy.no_tool_errors,
                },
                "trajectory": {
                    "order": c.expect.trajectory.order,
                    "allow_extra": c.expect.trajectory.allow_extra,
                    "calls": [
                        {"tool": e.tool, "args": e.args, "forbid_args": e.forbid_args}
                        for e in c.expect.trajectory.calls
                    ],
                },
                "response": {
                    "must_mention": c.expect.response.must_mention,
                    "must_not_mention": c.expect.response.must_not_mention,
                    "rubric": c.expect.response.rubric,
                    "matches": c.expect.response.matches,
                },
            }
            for c in sorted(self.cases, key=lambda c: c.id)
        ]
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def select(self, *, only: list[str] | None = None, tags: list[str] | None = None) -> list[Case]:
        """Filter cases by id and/or tag. Both filters must pass."""
        cases = self.cases
        if only:
            wanted = set(only)
            unknown = wanted - {c.id for c in cases}
            if unknown:
                raise SuiteError(f"no such case id(s): {sorted(unknown)}")
            cases = [c for c in cases if c.id in wanted]
        if tags:
            wanted_tags = set(tags)
            cases = [c for c in cases if wanted_tags & set(c.tags)]
        return cases


_SUITE_KEYS = {"name", "target", "model", "provider", "samples", "judge", "defaults", "cases"}
_DEFAULT_KEYS = {
    "order",
    "allow_extra",
    "never_calls",
    "always_calls",
    "terminal",
    "max_tool_calls",
    "min_tool_calls",
    "no_tool_errors",
}


def load_suite(path: str | Path) -> Suite:
    """Read and validate a suite file."""
    p = Path(path)
    if not p.is_file():
        raise SuiteError(f"suite file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SuiteError(f"{p}: invalid YAML: {exc}") from exc
    return parse_suite(raw, path=str(p))


def parse_suite(raw: Any, path: str = "<memory>") -> Suite:
    _require(isinstance(raw, dict), path, "the suite must be a mapping at the top level")
    _check_keys(raw, _SUITE_KEYS, path)

    name = raw.get("name")
    _require(isinstance(name, str) and name.strip(), f"{path}.name", "must be a non-empty string")
    target = raw.get("target")
    _require(
        isinstance(target, str) and ":" in target,
        f"{path}.target",
        "must look like 'module.path:AgentClass'",
    )

    defaults = raw.get("defaults") or {}
    _require(isinstance(defaults, dict), f"{path}.defaults", "must be a mapping")
    _check_keys(defaults, _DEFAULT_KEYS, f"{path}.defaults")
    if "order" in defaults:
        _require(defaults["order"] in ORDER_MODES, f"{path}.defaults.order", f"must be one of {list(ORDER_MODES)}")

    samples = raw.get("samples", 1)
    _require(
        isinstance(samples, int) and not isinstance(samples, bool) and samples >= 1,
        f"{path}.samples",
        "must be an integer >= 1",
    )

    cases_raw = raw.get("cases")
    _require(isinstance(cases_raw, list) and cases_raw, f"{path}.cases", "must be a non-empty list")
    cases = [Case.parse(c, f"{path}.cases[{i}]", defaults) for i, c in enumerate(cases_raw)]

    seen: dict[str, int] = {}
    for i, c in enumerate(cases):
        if c.id in seen:
            raise SuiteError(f"{path}.cases[{i}]: duplicate case id {c.id!r} (first seen at index {seen[c.id]})")
        seen[c.id] = i

    return Suite(
        name=name.strip(),
        target=target,
        cases=cases,
        model=str(raw.get("model") or "mock"),
        provider=str(raw.get("provider") or "mock"),
        samples=samples,
        judge=JudgeConfig.parse(raw.get("judge"), f"{path}.judge"),
        path=path,
        defaults=defaults,
    )
