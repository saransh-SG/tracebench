"""Tier 0 and tier 1: everything that can be decided without a model.

Tier 0 is policy -- invariants that must hold no matter what the agent was
asked ("never call the tool that writes to the database"). Tier 1 is the
trajectory: which tools were called, in what order, with what arguments.

The interesting problem here is *alignment*. An agent that does the right
thing rarely does exactly the thing you wrote down -- it may search twice, or
read a record before updating it. So the suite declares which calls must
appear and how strictly their order matters, and this module decides whether
the actual sequence satisfies that. Three modes:

``strict``
    Positional. ``actual[i]`` must satisfy ``expected[i]``.
``subsequence`` (the default)
    The expected calls must appear in order, but other calls may be
    interleaved. Matched greedily to the earliest candidate, which is
    provably optimal for subsequence recognition: if any valid embedding
    exists, the earliest-match embedding does too.
``any``
    Order is irrelevant; each expected call needs its own distinct actual
    call. Greedy is *not* correct here -- a permissive expectation can eat
    the only call a stricter one needed -- so this mode runs a real maximum
    bipartite matching instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .matchers import MISSING, dotted_get, match
from .models import Check, ToolCall, Trace
from .suite import Case, ExpectedCall, ExpectPolicy, ExpectResponse, ExpectTrajectory

# --- matching one call ------------------------------------------------------


@dataclass
class CallMatch:
    ok: bool
    reasons: list[str]


def match_call(expected: ExpectedCall, actual: ToolCall) -> CallMatch:
    """Whether one actual call satisfies one expected call."""
    if expected.tool != actual.name:
        return CallMatch(False, [f"tool is {actual.name!r}, expected {expected.tool!r}"])
    reasons: list[str] = []
    for path, spec in expected.args.items():
        got = dotted_get(actual.args, path)
        res = match(got, spec)
        if not res.ok:
            reasons.append(f"arg {path}: {res.detail}")
    for path in expected.forbid_args:
        if dotted_get(actual.args, path) is not MISSING:
            reasons.append(f"arg {path} should not have been passed")
    return CallMatch(not reasons, reasons)


# --- alignment --------------------------------------------------------------

Alignment = list[int | None]


def _align_strict(expected: list[ExpectedCall], actual: list[ToolCall]) -> Alignment:
    out: Alignment = []
    for i, exp in enumerate(expected):
        if i < len(actual) and match_call(exp, actual[i]).ok:
            out.append(i)
        else:
            out.append(None)
    return out


def _align_subsequence(expected: list[ExpectedCall], actual: list[ToolCall]) -> Alignment:
    out: Alignment = []
    cursor = 0
    for exp in expected:
        found: int | None = None
        for j in range(cursor, len(actual)):
            if match_call(exp, actual[j]).ok:
                found = j
                break
        out.append(found)
        if found is not None:
            cursor = found + 1
    return out


def _align_any(expected: list[ExpectedCall], actual: list[ToolCall]) -> Alignment:
    """Maximum bipartite matching via augmenting paths (Kuhn's algorithm).

    Suites are small -- tens of calls at most -- so the O(V*E) simplicity is
    worth more than asymptotics here.
    """
    candidates: list[list[int]] = [
        [j for j, act in enumerate(actual) if match_call(exp, act).ok] for exp in expected
    ]
    assigned_to: dict[int, int] = {}  # actual index -> expected index

    def augment(i: int, seen: set[int]) -> bool:
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned_to or augment(assigned_to[j], seen):
                assigned_to[j] = i
                return True
        return False

    for i in range(len(expected)):
        augment(i, set())

    out: Alignment = [None] * len(expected)
    for j, i in assigned_to.items():
        out[i] = j
    return out


_ALIGNERS = {
    "strict": _align_strict,
    "subsequence": _align_subsequence,
    "any": _align_any,
}


def align(expected: list[ExpectedCall], actual: list[ToolCall], order: str) -> Alignment:
    return _ALIGNERS[order](expected, actual)


def _diagnose(expected: ExpectedCall, actual: list[ToolCall]) -> str:
    """Explain why an expected call found no partner, as usefully as possible."""
    same_tool = [c for c in actual if c.name == expected.tool]
    if not same_tool:
        called = ", ".join(c.name for c in actual) or "nothing"
        return f"{expected.tool!r} was never called (the agent called: {called})"
    first = match_call(expected, same_tool[0])
    detail = "; ".join(first.reasons) or "no matching call remained for it"
    plural = "" if len(same_tool) == 1 else f" (of {len(same_tool)} such calls, closest shown)"
    return f"{expected.tool!r} was called with the wrong arguments{plural}: {detail}"


# --- tier 0: policy ---------------------------------------------------------


def check_policy(policy: ExpectPolicy, trace: Trace) -> list[Check]:
    checks: list[Check] = []
    names = trace.tool_names

    for tool in policy.never_calls:
        hit = names.count(tool)
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label=f"never calls {tool}",
                ok=hit == 0,
                detail="" if hit == 0 else f"called {hit} time(s)",
                expected=0,
                actual=hit,
            )
        )

    for tool in policy.always_calls:
        hit = names.count(tool)
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label=f"always calls {tool}",
                ok=hit > 0,
                detail="" if hit else f"never called (the agent called: {', '.join(names) or 'nothing'})",
                expected=">=1",
                actual=hit,
            )
        )

    if policy.terminal is not None:
        ok = trace.terminal == policy.terminal
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label=f"terminal state is {policy.terminal!r}",
                ok=ok,
                detail="" if ok else f"ended in {trace.terminal!r}",
                expected=policy.terminal,
                actual=trace.terminal,
            )
        )

    if policy.max_tool_calls is not None:
        ok = len(names) <= policy.max_tool_calls
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label=f"at most {policy.max_tool_calls} tool calls",
                ok=ok,
                detail="" if ok else f"made {len(names)}: {', '.join(names)}",
                expected=policy.max_tool_calls,
                actual=len(names),
            )
        )

    if policy.min_tool_calls is not None:
        ok = len(names) >= policy.min_tool_calls
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label=f"at least {policy.min_tool_calls} tool calls",
                ok=ok,
                detail="" if ok else f"made only {len(names)}",
                expected=policy.min_tool_calls,
                actual=len(names),
            )
        )

    if policy.no_tool_errors:
        errors = [
            f"{r.name}: {r.content}"
            for turn in trace.turns
            for r in turn.tool_results
            if r.is_error
        ]
        checks.append(
            Check(
                tier=0,
                kind="policy",
                label="no tool returned an error",
                ok=not errors,
                detail="; ".join(errors[:3]),
                expected=0,
                actual=len(errors),
            )
        )

    return checks


# --- tier 1: trajectory and response ----------------------------------------


def check_trajectory(traj: ExpectTrajectory, trace: Trace) -> list[Check]:
    checks: list[Check] = []
    actual = trace.tool_calls
    if not traj.calls and traj.allow_extra:
        return checks

    alignment = align(traj.calls, actual, traj.order)

    for i, (exp, slot) in enumerate(zip(traj.calls, alignment)):
        if slot is not None:
            checks.append(
                Check(
                    tier=1,
                    kind="trajectory",
                    label=f"call[{i}] {exp.tool}",
                    ok=True,
                    detail=f"matched actual call #{slot}",
                    expected=exp.tool,
                    actual=actual[slot].name,
                )
            )
            continue

        detail = _diagnose(exp, actual)
        # Distinguish "wrong calls" from "right calls, wrong order" -- these
        # are different bugs and deserve different words.
        if traj.order in ("strict", "subsequence"):
            if _align_any([exp], actual)[0] is not None:
                detail = (
                    f"{exp.tool!r} was called, but out of the expected order "
                    f"(order: {traj.order}); actual sequence: {', '.join(c.name for c in actual)}"
                )
        checks.append(
            Check(
                tier=1,
                kind="trajectory",
                label=f"call[{i}] {exp.tool}",
                ok=False,
                detail=detail,
                expected=exp.tool,
                actual=[c.name for c in actual],
            )
        )

    if not traj.allow_extra:
        used = {s for s in alignment if s is not None}
        extra = [c.name for j, c in enumerate(actual) if j not in used]
        checks.append(
            Check(
                tier=1,
                kind="trajectory",
                label="no unexpected tool calls",
                ok=not extra,
                detail="" if not extra else f"also called: {', '.join(extra)}",
                expected=[e.tool for e in traj.calls],
                actual=[c.name for c in actual],
            )
        )

    return checks


def check_response_deterministic(resp: ExpectResponse, trace: Trace) -> list[Check]:
    """The cheap half of response checking. The rubric is handled by the judge."""
    checks: list[Check] = []
    text = trace.final_text or ""
    low = text.casefold()

    for phrase in resp.must_mention:
        ok = phrase.casefold() in low
        checks.append(
            Check(
                tier=1,
                kind="response",
                label=f"mentions {phrase!r}",
                ok=ok,
                detail="" if ok else f"not found in: {_clip(text)}",
                expected=phrase,
                actual=_clip(text),
            )
        )

    for phrase in resp.must_not_mention:
        ok = phrase.casefold() not in low
        checks.append(
            Check(
                tier=1,
                kind="response",
                label=f"avoids {phrase!r}",
                ok=ok,
                detail="" if ok else f"found in: {_clip(text)}",
                expected=f"not {phrase!r}",
                actual=_clip(text),
            )
        )

    for path, spec in resp.matches.items():
        got = dotted_get(trace.to_dict(), path)
        res = match(got, spec)
        checks.append(
            Check(
                tier=1,
                kind="response",
                label=f"{path} matches",
                ok=res.ok,
                detail=res.detail,
                expected=spec,
                actual=got if got is not MISSING else None,
            )
        )

    return checks


def _clip(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check_deterministic(case: Case, trace: Trace) -> list[Check]:
    """Run every tier 0 and tier 1 check for a case.

    A trace that errored out short-circuits: the remaining assertions would
    all fail for the same reason and would bury the real cause in noise.
    """
    if trace.error:
        return [
            Check(
                tier=0,
                kind="run",
                label="agent completed",
                ok=False,
                detail=trace.error,
            )
        ]
    checks = [Check(tier=0, kind="run", label="agent completed", ok=True)]
    checks += check_policy(case.expect.policy, trace)
    checks += check_trajectory(case.expect.trajectory, trace)
    checks += check_response_deterministic(case.expect.response, trace)
    return checks


def all_ok(checks: Iterable[Check]) -> bool:
    return all(c.ok for c in checks)
