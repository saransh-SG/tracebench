"""Orchestration: run a suite and produce a :class:`RunResult`.

Three things here are not obvious and are the reason this file exists rather
than a for-loop at the call site.

**Sampling.** Each case can be run *k* times. A single sample tells you
whether the agent passed once, which is not the question. Samples that
disagree are reported as ``flaky`` in their own right, never rounded to the
majority -- a case that passes two runs in three is a different and usually
worse problem than one that fails outright, and collapsing it hides that.

**Judging is conditional.** The tier-2 rubric only runs when tiers 0 and 1
have already passed. If the agent called the wrong tool, asking a model
whether the prose was nice costs money to learn nothing.

**Budget.** A runaway agent loop inside a 300-case suite is a large bill
arriving quietly. The runner tracks cumulative usage, stops cleanly when the
cap is hit, marks the run partial, and skips what it did not reach rather
than reporting those cases as passes.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable

from .agent import Agent
from .assertions import check_deterministic
from .judge import Judge
from .models import (
    ERROR,
    FAIL,
    FLAKY,
    PASS,
    SKIPPED,
    CaseVerdict,
    Check,
    RunResult,
    SampleVerdict,
    Trace,
    Usage,
)
from .providers.base import Provider, ProviderError
from .suite import Case, Suite

ProgressFn = Callable[[str, CaseVerdict | None], None]


class BudgetExceeded(RuntimeError):
    """Raised internally when the token cap is reached mid-run."""


@dataclass
class RunConfig:
    samples: int | None = None
    concurrency: int = 4
    max_turns: int = 8
    budget_tokens: int | None = None
    judge_enabled: bool = True
    include_traces: bool = False
    # Set only when the caller explicitly asked for a deterministic-only run.
    # It does not change what is graded -- an ungraded rubric is ungraded
    # either way -- it records that the omission was deliberate, so the report
    # can say so and the gate can tell intent from accident.
    deterministic_only: bool = False

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.samples is not None and self.samples < 1:
            raise ValueError("samples must be at least 1")
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if self.budget_tokens is not None and self.budget_tokens < 1:
            raise ValueError("budget_tokens must be positive")


@dataclass
class _Shared:
    """Accumulators touched by several worker threads."""

    usage: Usage = field(default_factory=Usage)
    degraded: bool = False
    degraded_reason: str = ""
    budget_exceeded: bool = False
    ungraded_rubrics: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def count_ungraded_rubric(self) -> None:
        with self.lock:
            self.ungraded_rubrics += 1

    def add_usage(self, usage: Usage, cap: int | None) -> None:
        with self.lock:
            self.usage = self.usage + usage
            if cap is not None:
                spent = self.usage.input_tokens + self.usage.output_tokens
                if spent >= cap:
                    self.budget_exceeded = True

    def stop_requested(self) -> bool:
        with self.lock:
            return self.budget_exceeded

    def mark_degraded(self, reason: str) -> None:
        with self.lock:
            self.degraded = True
            if not self.degraded_reason:
                self.degraded_reason = reason


class Runner:
    """Runs one suite against one agent."""

    def __init__(
        self,
        suite: Suite,
        agent: Agent,
        provider: Provider,
        *,
        judge: Judge | None = None,
        config: RunConfig | None = None,
        progress: ProgressFn | None = None,
    ):
        self.suite = suite
        self.agent = agent
        self.provider = provider
        self.judge = judge
        self.config = config or RunConfig()
        self.progress = progress

    # --- one sample ----------------------------------------------------

    def _run_sample(self, case: Case, sample: int, shared: _Shared) -> SampleVerdict:
        if shared.stop_requested():
            return SampleVerdict(case.id, sample, SKIPPED, [
                Check(tier=0, kind="run", label="budget", ok=True, detail="skipped: token budget reached")
            ])

        started = time.perf_counter()
        # The agent receives the turn cap through its context. Before this, the
        # --max-turns flag was parsed, stored and never handed to anyone, so it
        # silently did nothing. A case that sets max_turns itself still wins.
        context = dict(case.context)
        context.setdefault("max_turns", self.config.max_turns)
        try:
            trace = self.agent.run(case.prompt, context, self.provider, sample=sample)
        except ProviderError as exc:
            trace = Trace(case_id=case.id, sample=sample, error=str(exc), terminal="provider_error")
        except Exception as exc:  # noqa: BLE001 - a broken agent is a result, not a crash
            trace = Trace(
                case_id=case.id,
                sample=sample,
                error=f"the agent raised {type(exc).__name__}: {exc}",
                terminal="agent_error",
            )
        if not trace.duration_ms:
            trace.duration_ms = int((time.perf_counter() - started) * 1000)
        trace.case_id, trace.sample = case.id, sample

        shared.add_usage(trace.usage, self.config.budget_tokens)

        checks = check_deterministic(case, trace)
        status = PASS if all(c.ok for c in checks) else (ERROR if trace.error else FAIL)
        verdict = SampleVerdict(case.id, sample, status, checks, trace=trace)

        # Tier 2 only when the cheap tiers are clean.
        if status == PASS and case.needs_judge and self.config.judge_enabled and self.judge:
            rubric = case.expect.response.rubric or ""
            jv = self.judge.grade(rubric, case.prompt, trace)
            # Judge calls are model calls: they belong in the run's accounting
            # and under the same budget cap as the agent's own.
            shared.add_usage(jv.usage, self.config.budget_tokens)
            if jv.degraded:
                verdict.judge_degraded = True
                verdict.status = SKIPPED
                verdict.checks.append(
                    Check(tier=2, kind="rubric", label="rubric (NOT GRADED)", ok=False, detail=jv.summary)
                )
                shared.mark_degraded(jv.error or "judge unavailable")
                shared.count_ungraded_rubric()
            else:
                from .judge import _rubric_label

                verdict.checks.append(
                    Check(
                        tier=2,
                        kind="rubric",
                        label=_rubric_label(rubric),
                        ok=jv.ok,
                        detail=jv.summary,
                        expected=rubric,
                        actual=trace.final_text[:400],
                    )
                )
                if not jv.ok:
                    verdict.status = FAIL
        elif case.needs_judge and status == PASS and not (self.config.judge_enabled and self.judge):
            # Only a sample that passed the cheap tiers has a rubric worth
            # reporting as ungraded. `status == PASS` is load-bearing: without
            # it, a sample that had already FAILED tier 0 -- a wrong tool call,
            # free and certain evidence -- was overwritten with SKIPPED, and the
            # finding disappeared. A judged run would not have graded that
            # rubric either, because tier 2 is gated on the cheap tiers passing,
            # so there is no grading gap to report and nothing to override: the
            # deterministic verdict stands exactly as a full run would leave it.
            #
            # The case asked for a rubric and no rubric was applied. Before this
            # was fixed the check was recorded as ok=True and the case scored as
            # a pass, so a wording regression that only a rubric can catch came
            # back as a clean green run with a perfect score.
            why = (
                "deterministic-only run: rubric not applied"
                if self.config.deterministic_only
                else "no judge was available, so the rubric was not applied"
            )
            verdict.status = SKIPPED
            verdict.checks.append(
                Check(tier=2, kind="rubric", label="rubric (NOT GRADED)", ok=False, detail=why)
            )
            shared.count_ungraded_rubric()
            if not self.config.deterministic_only:
                shared.mark_degraded("a rubric was required but no judge was available")

        return verdict

    # --- aggregation ---------------------------------------------------

    @staticmethod
    def _collapse(case: Case, samples: list[SampleVerdict]) -> CaseVerdict:
        graded = [s for s in samples if s.status != SKIPPED]
        if not graded:
            return CaseVerdict(case.id, SKIPPED, 0.0, case.weight, samples, list(case.tags))

        passes = sum(1 for s in graded if s.status == PASS)
        rate = passes / len(graded)
        if passes == len(graded):
            status = PASS
        elif passes == 0:
            status = ERROR if all(s.status == ERROR for s in graded) else FAIL
        else:
            status = FLAKY
        return CaseVerdict(case.id, status, rate, case.weight, samples, list(case.tags))

    # --- the run -------------------------------------------------------

    def run(self, cases: list[Case] | None = None) -> RunResult:
        cases = cases if cases is not None else self.suite.cases
        result = RunResult(
            suite_name=self.suite.name,
            suite_path=self.suite.path,
            suite_fingerprint=self.suite.fingerprint,
            target=self.suite.target,
            provider=self.provider.name,
            model=self.suite.model,
            samples=self.config.samples or self.suite.samples,
        )
        shared = _Shared()

        jobs: list[tuple[Case, int]] = []
        for case in cases:
            k = case.samples or self.config.samples or self.suite.samples
            jobs.extend((case, s) for s in range(k))

        collected: dict[str, list[SampleVerdict]] = {c.id: [] for c in cases}

        if self.config.concurrency == 1:
            for case, sample in jobs:
                collected[case.id].append(self._run_sample(case, sample, shared))
        else:
            with ThreadPoolExecutor(max_workers=self.config.concurrency) as pool:
                futures = {
                    pool.submit(self._run_sample, case, sample, shared): case.id
                    for case, sample in jobs
                }
                for fut in as_completed(futures):
                    collected[futures[fut]].append(fut.result())

        for case in cases:
            samples = sorted(collected[case.id], key=lambda s: s.sample)
            verdict = self._collapse(case, samples)
            result.cases.append(verdict)
            if self.progress:
                self.progress(case.id, verdict)

        result.usage = shared.usage
        result.degraded = shared.degraded
        result.degraded_reason = shared.degraded_reason
        result.budget_exceeded = shared.budget_exceeded
        result.ungraded_rubrics = shared.ungraded_rubrics
        result.deterministic_only = self.config.deterministic_only
        result.finished_at = time.time()
        return result
