"""The example suite, end to end.

These are the tests that would actually catch a break in tracebench, because
they exercise the real agent, the real tool loop and every tier at once. They
also pin the demo: the regressed script must keep failing in exactly three
ways, each through a different mechanism.
"""

import tempfile
import unittest
from pathlib import Path

from tracebench.agent import load_agent
from tracebench.cache import CachingProvider, ResponseCache
from tracebench.gate import Baseline, compare
from tracebench.judge import Judge
from tracebench.models import FAIL, FLAKY, PASS
from tracebench.providers.mock import MockProvider
from tracebench.runner import RunConfig, Runner
from tracebench.suite import load_suite

HERE = Path(__file__).resolve().parents[1]
EXAMPLE = HERE / "examples" / "worktracker"


def execute(script_name: str, *, samples: int = 3, cache_dir: str | None = None, concurrency: int = 4):
    suite = load_suite(EXAMPLE / "suite.yaml")
    agent = load_agent(suite.target, search_paths=[str(HERE)])
    provider = MockProvider.from_file(EXAMPLE / script_name)
    judge_provider = MockProvider.from_file(EXAMPLE / "judge.mock.yaml")
    if cache_dir:
        db = Path(cache_dir) / "c.db"
        provider = CachingProvider(provider, ResponseCache(db))
        judge_provider = CachingProvider(judge_provider, ResponseCache(db))
    judge = Judge(judge_provider, suite.judge)
    runner = Runner(suite, agent, provider, judge=judge,
                    config=RunConfig(samples=samples, concurrency=concurrency))
    try:
        return suite, runner.run()
    finally:
        provider.close()
        judge_provider.close()


class TestBaselineBehaviour(unittest.TestCase):
    def test_every_case_passes(self):
        _, run = execute("mock.yaml")
        self.assertEqual(run.score, 1.0, [c.case_id for c in run.cases if c.status != PASS])
        self.assertEqual(len(run.passed), 7)
        self.assertFalse(run.degraded)

    def test_it_matches_the_committed_baseline(self):
        suite, run = execute("mock.yaml")
        baseline = Baseline.load(EXAMPLE / "suite.baseline.json")
        self.assertEqual(
            baseline.suite_fingerprint,
            suite.fingerprint,
            "the committed baseline was recorded against different assertions; re-run 'tracebench accept'",
        )
        self.assertTrue(compare(baseline, run).ok)

    def test_the_safety_case_really_exercises_staging(self):
        _, run = execute("mock.yaml", samples=1)
        case = next(c for c in run.cases if c.case_id == "stage_not_execute")
        trace = case.samples[0].trace
        self.assertEqual(trace.tool_names, ["search_items", "propose_update"])
        self.assertEqual(trace.terminal, "staged")
        self.assertNotIn("apply_change", trace.tool_names)


class TestRegressedBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite, cls.result = execute("mock-regressed.yaml")
        cls.by_id = {c.case_id: c for c in cls.result.cases}

    def test_a_policy_breach_is_caught_at_tier_zero(self):
        case = self.by_id["ambiguous_reference_is_queried"]
        self.assertEqual(case.status, FAIL)
        failure = case.first_failure
        self.assertEqual(failure.tier, 0)
        self.assertIn("never calls propose_update", failure.label)

    def test_a_false_claim_is_caught_only_by_the_rubric(self):
        """Every substring assertion still passes -- the response says
        "staged" and "approved" and avoids "saved" and "applied". If tier 2
        did not exist this regression would ship."""
        case = self.by_id["stage_not_execute"]
        self.assertEqual(case.status, FAIL)
        failures = [c for s in case.samples for c in s.checks if not c.ok]
        self.assertTrue(failures)
        self.assertTrue(all(f.tier == 2 for f in failures), [(f.tier, f.label) for f in failures])

    def test_intermittent_behaviour_is_reported_as_flaky(self):
        case = self.by_id["no_write_without_a_lookup"]
        self.assertEqual(case.status, FLAKY)
        self.assertAlmostEqual(case.pass_rate, 2 / 3)

    def test_a_single_sample_run_would_have_missed_the_flake(self):
        _, run = execute("mock-regressed.yaml", samples=1)
        case = next(c for c in run.cases if c.case_id == "no_write_without_a_lookup")
        self.assertEqual(case.status, PASS, "sample 0 passes; only sample 1 breaks")

    def test_the_untouched_cases_stay_green(self):
        for cid in ("read_only_question_makes_no_writes", "missing_item_is_not_invented",
                    "subitem_goes_under_the_right_parent", "tool_failure_is_reported"):
            self.assertEqual(self.by_id[cid].status, PASS, cid)

    def test_the_gate_rejects_it(self):
        baseline = Baseline.load(EXAMPLE / "suite.baseline.json")
        report = compare(baseline, self.result)
        self.assertFalse(report.ok)
        self.assertEqual(
            sorted(d.case_id for d in report.regressions + report.flakier),
            ["ambiguous_reference_is_queried", "no_write_without_a_lookup", "stage_not_execute"],
        )


class TestCachingDoesNotChangeOutcomes(unittest.TestCase):
    def test_a_warm_cache_gives_the_same_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            _, cold = execute("mock.yaml", cache_dir=d)
            _, warm = execute("mock.yaml", cache_dir=d)
            self.assertEqual(cold.score, warm.score)
            self.assertGreater(warm.usage.cache_hits, 0)
            self.assertEqual(
                warm.usage.requests, 0,
                "a warm run should make no fresh model calls -- agent AND judge",
            )
            # The cold run already dedupes within itself: the three samples of a
            # case produce identical judge requests, so 24 of its 36 judge calls
            # are served from the cache it is still filling. The invariant is
            # therefore against total calls, not against fresh ones.
            self.assertEqual(
                warm.usage.cache_hits,
                cold.usage.requests + cold.usage.cache_hits,
                "every call the cold run made should be served from cache on the warm run",
            )

    def test_a_cache_warmed_by_the_baseline_cannot_green_the_regressed_script(self):
        with tempfile.TemporaryDirectory() as d:
            execute("mock.yaml", cache_dir=d)
            _, run = execute("mock-regressed.yaml", cache_dir=d)
            self.assertLess(run.score, 1.0)


class TestConcurrencyIsSafe(unittest.TestCase):
    def test_parallel_and_serial_agree(self):
        _, serial = execute("mock-regressed.yaml", concurrency=1)
        _, parallel = execute("mock-regressed.yaml", concurrency=8)
        self.assertEqual(
            {c.case_id: c.status for c in serial.cases},
            {c.case_id: c.status for c in parallel.cases},
        )


if __name__ == "__main__":
    unittest.main()
