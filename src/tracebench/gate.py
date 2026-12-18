"""The ratchet.

A suite score is a number. A merge decision is a yes or a no. This module
turns the first into the second, and the rule it enforces is the whole point
of the project:

    **No case may go from passing to not passing, whatever the average does.**

Gating on an aggregate is the common mistake. "Accuracy went from 0.86 to
0.88, ship it" can hide three newly-broken cases behind five newly-fixed
ones, and the three that broke are often the ones someone added precisely
because they mattered. So the comparison is per case, and the aggregate is
only a secondary guard.

Equally, a *flaky* case is never treated as a pass. If it passed before and
now passes two runs in three, that is a regression; the behaviour changed,
and the fact that the change is intermittent makes it worse, not better.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import ERROR, FAIL, FLAKY, PASS, SKIPPED, RunResult

# Higher is better. SKIPPED is deliberately absent: it is not a point on this
# scale but an absence of evidence, and is handled separately.
_RANK = {PASS: 3, FLAKY: 2, FAIL: 1, ERROR: 0}


class BaselineError(ValueError):
    """A missing or malformed baseline file."""


@dataclass
class Baseline:
    suite_name: str = ""
    suite_fingerprint: str = ""
    created_at: float = 0.0
    run_id: str = ""
    score: float = 0.0
    cases: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def from_run(run: RunResult) -> "Baseline":
        return Baseline(
            suite_name=run.suite_name,
            suite_fingerprint=run.suite_fingerprint,
            created_at=time.time(),
            run_id=run.run_id,
            score=round(run.score, 4),
            cases={
                c.case_id: {"status": c.status, "pass_rate": round(c.pass_rate, 4), "weight": c.weight}
                for c in run.cases
            },
        )

    def to_dict(self) -> dict:
        return {
            "suite_name": self.suite_name,
            "suite_fingerprint": self.suite_fingerprint,
            "created_at": self.created_at,
            "run_id": self.run_id,
            "score": self.score,
            "cases": self.cases,
        }

    @staticmethod
    def from_dict(d: Any) -> "Baseline":
        if not isinstance(d, dict):
            raise BaselineError("a baseline must be a JSON object")
        cases = d.get("cases")
        if not isinstance(cases, dict):
            raise BaselineError("a baseline needs a 'cases' object")
        for cid, entry in cases.items():
            if not isinstance(entry, dict) or "status" not in entry:
                raise BaselineError(f"baseline case {cid!r} needs a 'status'")
        return Baseline(
            suite_name=str(d.get("suite_name", "")),
            suite_fingerprint=str(d.get("suite_fingerprint", "")),
            created_at=float(d.get("created_at", 0.0) or 0.0),
            run_id=str(d.get("run_id", "")),
            score=float(d.get("score", 0.0) or 0.0),
            cases=cases,
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @staticmethod
    def load(path: str | Path) -> "Baseline":
        p = Path(path)
        if not p.is_file():
            raise BaselineError(
                f"no baseline at {p}. Run 'tracebench run' and then 'tracebench accept' to record the "
                f"current behaviour as the line to hold."
            )
        try:
            return Baseline.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise BaselineError(f"{p}: invalid JSON: {exc}") from exc


@dataclass
class GateConfig:
    score_epsilon: float = 0.0
    allow_new_failures: bool = False
    allow_degraded: bool = False
    flake_tolerance: float = 0.0
    # A run that skipped rubrics the suite asked for is refused by default,
    # whether the omission was deliberate or an outage. Opting in is explicit.
    allow_ungraded: bool = False


@dataclass
class CaseDelta:
    case_id: str
    before: str
    after: str
    before_rate: float = 0.0
    after_rate: float = 0.0
    note: str = ""


@dataclass
class GateReport:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)
    regressions: list[CaseDelta] = field(default_factory=list)
    improvements: list[CaseDelta] = field(default_factory=list)
    new_cases: list[CaseDelta] = field(default_factory=list)
    removed_cases: list[str] = field(default_factory=list)
    flakier: list[CaseDelta] = field(default_factory=list)
    not_graded: list[CaseDelta] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    score_before: float = 0.0
    score_after: float = 0.0

    @property
    def score_delta(self) -> float:
        return self.score_after - self.score_before

    def to_dict(self) -> dict:
        def deltas(items: list[CaseDelta]) -> list[dict]:
            return [
                {
                    "case_id": d.case_id,
                    "before": d.before,
                    "after": d.after,
                    "before_rate": d.before_rate,
                    "after_rate": d.after_rate,
                    "note": d.note,
                }
                for d in items
            ]

        return {
            "ok": self.ok,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "score_before": round(self.score_before, 4),
            "score_after": round(self.score_after, 4),
            "score_delta": round(self.score_delta, 4),
            "regressions": deltas(self.regressions),
            "improvements": deltas(self.improvements),
            "new_cases": deltas(self.new_cases),
            "removed_cases": self.removed_cases,
            "flakier": deltas(self.flakier),
            "not_graded": deltas(self.not_graded),
        }


def _shared_scores(baseline: Baseline, run: RunResult) -> tuple[float, float, int]:
    """Weighted pass fraction on both sides, over the cases they have in common.

    Cases that only one side graded are left out entirely rather than counted
    as failures, so the number answers one question only: did the behaviour
    that both runs measured get worse?
    """
    before_total = after_total = before_got = after_got = 0.0
    shared = 0
    for case in run.cases:
        prior = baseline.cases.get(case.case_id)
        if prior is None or case.status == SKIPPED or prior.get("status") == SKIPPED:
            continue
        shared += 1
        weight = float(prior.get("weight", case.weight) or 1.0)
        before_total += weight
        after_total += case.weight
        if prior.get("status") == PASS:
            before_got += weight
        if case.status == PASS:
            after_got += case.weight
    before = before_got / before_total if before_total else 0.0
    after = after_got / after_total if after_total else 0.0
    return before, after, shared


def compare(baseline: Baseline, run: RunResult, config: GateConfig | None = None) -> GateReport:
    """Decide whether ``run`` may replace ``baseline``."""
    cfg = config or GateConfig()
    report = GateReport(score_before=baseline.score, score_after=run.score)

    if baseline.suite_fingerprint and run.suite_fingerprint != baseline.suite_fingerprint:
        report.warnings.append(
            f"the suite's assertions changed since the baseline was recorded "
            f"({baseline.suite_fingerprint} -> {run.suite_fingerprint}); cases present in both "
            f"are still compared, but review the baseline before trusting the score delta"
        )

    for case in run.cases:
        prior = baseline.cases.get(case.case_id)
        before = str(prior.get("status")) if prior else ""
        before_rate = float(prior.get("pass_rate", 0.0)) if prior else 0.0
        delta = CaseDelta(case.case_id, before or "(new)", case.status, before_rate, case.pass_rate)

        if prior is None:
            report.new_cases.append(delta)
            if case.status not in (PASS, SKIPPED) and not cfg.allow_new_failures:
                report.ok = False
                report.reasons.append(
                    f"new case {case.case_id!r} does not pass ({case.status}); "
                    f"pass --allow-new-failures to add it red on purpose"
                )
            continue

        if before == SKIPPED and case.status not in (PASS, SKIPPED):
            # A baseline that recorded no verdict is an absence of evidence, not
            # permission to fail. This used to fall into the branch below, which
            # `continue`s before comparing anything -- so a case marked
            # `skipped` in the baseline could fail or error on every run
            # afterwards and the gate would report nothing at all. Baselines
            # acquire `skipped` entries easily (a run cut short by --budget, or
            # one where rubrics were not graded), which is how a gate goes
            # permanently blind on a case by accident rather than by choice.
            report.regressions.append(delta)
            report.ok = False
            report.reasons.append(
                f"{case.case_id!r} is {case.status}, and the baseline recorded no verdict for it "
                f"(it was skipped when the baseline was written) -- a case the baseline never "
                f"graded is not a case that is allowed to fail"
            )
            continue

        if case.status == SKIPPED or before == SKIPPED:
            delta.note = "not graded in one of the two runs"
            report.not_graded.append(delta)
            continue

        now, then = _RANK.get(case.status, 0), _RANK.get(before, 0)
        if now < then:
            report.regressions.append(delta)
            report.ok = False
            report.reasons.append(
                f"{case.case_id!r} regressed: {before} -> {case.status}"
                + (f" (pass rate {before_rate:.0%} -> {case.pass_rate:.0%})" if case.status == FLAKY else "")
            )
        elif now > then:
            report.improvements.append(delta)
        elif case.status == FLAKY and case.pass_rate < before_rate - cfg.flake_tolerance:
            delta.note = "still flaky, but flakier than before"
            report.flakier.append(delta)
            report.ok = False
            report.reasons.append(
                f"{case.case_id!r} grew flakier: pass rate {before_rate:.0%} -> {case.pass_rate:.0%}"
            )

    live = {c.case_id for c in run.cases}
    report.removed_cases = sorted(set(baseline.cases) - live)
    if report.removed_cases:
        report.warnings.append(
            f"{len(report.removed_cases)} baseline case(s) were not run: {', '.join(report.removed_cases[:5])}"
            + (" ..." if len(report.removed_cases) > 5 else "")
        )

    # Secondary guard: catches shifts that no single case regression explains,
    # such as a weight change. It is computed over the cases the two runs have
    # in common, so that deliberately adding a red case under
    # --allow-new-failures does not trip it -- otherwise that flag could never
    # actually let anything through.
    before_shared, after_shared, shared_n = _shared_scores(baseline, run)
    if shared_n and after_shared < before_shared - cfg.score_epsilon:
        report.ok = False
        report.reasons.append(
            f"score fell from {before_shared:.3f} to {after_shared:.3f} across the "
            f"{shared_n} case(s) shared with the baseline (tolerance {cfg.score_epsilon:.3f})"
        )

    if run.ungraded_rubrics and not cfg.allow_ungraded:
        report.ok = False
        how = "deterministic-only run" if run.deterministic_only else "no judge was available"
        report.reasons.append(
            f"{run.ungraded_rubrics} rubric(s) the suite requires were not graded ({how}); "
            f"a case whose rubric never ran has not passed, it was not checked -- "
            f"pass --allow-ungraded to accept a partially graded run"
        )

    if run.degraded and not cfg.allow_degraded:
        report.ok = False
        report.reasons.append(
            f"the run was degraded ({run.degraded_reason or 'judge unavailable'}); "
            f"a partial result must not be read as a pass -- pass --allow-degraded to accept it"
        )

    if run.budget_exceeded:
        report.ok = False
        report.reasons.append("the token budget was reached before every case ran; the result is incomplete")

    return report
