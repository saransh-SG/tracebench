import json
import tempfile
import unittest
from pathlib import Path

from tracebench.gate import Baseline, BaselineError, GateConfig, compare
from tracebench.models import ERROR, FAIL, FLAKY, PASS, SKIPPED, CaseVerdict, RunResult


def run_with(cases, *, degraded=False, budget=False, fingerprint="fp1"):
    r = RunResult(suite_name="s", suite_fingerprint=fingerprint)
    r.cases = [CaseVerdict(cid, status, rate, weight) for cid, status, rate, weight in cases]
    r.degraded = degraded
    r.degraded_reason = "judge unavailable" if degraded else ""
    r.budget_exceeded = budget
    return r


def baseline_of(cases, fingerprint="fp1", score=None):
    run = run_with(cases, fingerprint=fingerprint)
    b = Baseline.from_run(run)
    if score is not None:
        b.score = score
    return b


GREEN = [("a", PASS, 1.0, 1.0), ("b", PASS, 1.0, 1.0)]


class TestRatchet(unittest.TestCase):
    def test_unchanged_passes(self):
        report = compare(baseline_of(GREEN), run_with(GREEN))
        self.assertTrue(report.ok)
        self.assertEqual(report.reasons, [])

    def test_a_single_regression_fails_the_gate(self):
        report = compare(baseline_of(GREEN), run_with([("a", PASS, 1.0, 1.0), ("b", FAIL, 0.0, 1.0)]))
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.regressions], ["b"])
        self.assertIn("'b' regressed: pass -> fail", report.reasons[0])

    def test_a_rising_average_cannot_hide_a_broken_case(self):
        """The reason the gate is per case: three fixes and one break is still
        a break, and the aggregate would call it an improvement."""
        before = baseline_of([("a", FAIL, 0, 1), ("b", FAIL, 0, 1), ("c", FAIL, 0, 1), ("keystone", PASS, 1, 1)])
        after = run_with([("a", PASS, 1, 1), ("b", PASS, 1, 1), ("c", PASS, 1, 1), ("keystone", FAIL, 0, 1)])
        report = compare(before, after)
        self.assertGreater(report.score_delta, 0)
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.regressions], ["keystone"])

    def test_becoming_flaky_is_a_regression(self):
        report = compare(baseline_of(GREEN), run_with([("a", PASS, 1.0, 1.0), ("b", FLAKY, 0.67, 1.0)]))
        self.assertFalse(report.ok)
        self.assertIn("pass rate 100% -> 67%", report.reasons[0])

    def test_getting_flakier_while_staying_flaky_is_a_regression(self):
        before = baseline_of([("a", FLAKY, 0.9, 1.0)])
        report = compare(before, run_with([("a", FLAKY, 0.4, 1.0)]))
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.flakier], ["a"])

    def test_flake_tolerance_absorbs_small_wobble(self):
        before = baseline_of([("a", FLAKY, 0.7, 1.0)])
        report = compare(before, run_with([("a", FLAKY, 0.66, 1.0)]), GateConfig(flake_tolerance=0.1))
        self.assertTrue(report.ok)

    def test_improvements_are_recorded_and_allowed(self):
        before = baseline_of([("a", FAIL, 0.0, 1.0)])
        report = compare(before, run_with([("a", PASS, 1.0, 1.0)]))
        self.assertTrue(report.ok)
        self.assertEqual([d.case_id for d in report.improvements], ["a"])

    def test_error_ranks_below_fail(self):
        before = baseline_of([("a", FAIL, 0.0, 1.0)])
        self.assertFalse(compare(before, run_with([("a", ERROR, 0.0, 1.0)])).ok)


class TestNewRemovedAndSkipped(unittest.TestCase):
    def test_a_new_passing_case_is_fine(self):
        report = compare(baseline_of([("a", PASS, 1, 1)]), run_with([("a", PASS, 1, 1), ("b", PASS, 1, 1)]))
        self.assertTrue(report.ok)
        self.assertEqual([d.case_id for d in report.new_cases], ["b"])

    def test_a_new_failing_case_fails_unless_allowed(self):
        after = run_with([("a", PASS, 1, 1), ("b", FAIL, 0, 1)])
        self.assertFalse(compare(baseline_of([("a", PASS, 1, 1)]), after).ok)
        self.assertTrue(compare(baseline_of([("a", PASS, 1, 1)]), after, GateConfig(allow_new_failures=True)).ok)

    def test_removed_cases_warn_without_failing(self):
        report = compare(baseline_of(GREEN), run_with([("a", PASS, 1, 1)]))
        self.assertTrue(report.ok)
        self.assertEqual(report.removed_cases, ["b"])
        self.assertTrue(report.warnings)

    def test_an_ungraded_case_is_neither_a_pass_nor_a_regression(self):
        report = compare(baseline_of([("a", PASS, 1, 1)]), run_with([("a", SKIPPED, 0, 1)]))
        self.assertEqual([d.case_id for d in report.not_graded], ["a"])
        self.assertEqual(report.regressions, [])


class TestRunLevelGuards(unittest.TestCase):
    def test_a_degraded_run_cannot_pass_silently(self):
        after = run_with(GREEN, degraded=True)
        self.assertFalse(compare(baseline_of(GREEN), after).ok)
        self.assertTrue(compare(baseline_of(GREEN), after, GateConfig(allow_degraded=True)).ok)

    def test_an_incomplete_run_cannot_pass_at_all(self):
        report = compare(baseline_of(GREEN), run_with(GREEN, budget=True), GateConfig(allow_degraded=True))
        self.assertFalse(report.ok)
        self.assertIn("incomplete", report.reasons[0])

    def test_a_reweighted_suite_is_caught_by_the_aggregate_guard(self):
        """No per-case status changed, but the weights moved, so the behaviour
        the suite measures is worse than it was."""
        before = baseline_of([("a", PASS, 1, 1.0), ("b", FAIL, 0, 1.0)])
        after = run_with([("a", PASS, 1, 1.0), ("b", FAIL, 0, 9.0)])
        report = compare(before, after)
        self.assertFalse(report.ok)
        self.assertTrue(any("score fell" in r for r in report.reasons))

    def test_the_aggregate_guard_ignores_cases_the_baseline_never_saw(self):
        """Otherwise --allow-new-failures could never let anything through:
        the new red case would drag the average down on its own."""
        before = baseline_of([("a", PASS, 1, 1)])
        after = run_with([("a", PASS, 1, 1), ("new", FAIL, 0, 1)])
        report = compare(before, after, GateConfig(allow_new_failures=True))
        self.assertTrue(report.ok, report.reasons)
        self.assertLess(after.score, before.score)

    def test_score_epsilon_absorbs_noise(self):
        before = baseline_of([("a", PASS, 1.0, 1.0), ("b", PASS, 1.0, 1.0)])
        after = run_with([("a", PASS, 1.0, 1.0), ("b", FLAKY, 0.8, 1.0)])
        self.assertFalse(compare(before, after, GateConfig(score_epsilon=1.0)).ok,
                         "a per-case regression is never absorbed by the epsilon")

    def test_a_changed_suite_warns_but_still_compares_shared_cases(self):
        report = compare(baseline_of(GREEN, fingerprint="old"), run_with(GREEN, fingerprint="new"))
        self.assertTrue(report.ok)
        self.assertTrue(any("assertions changed" in w for w in report.warnings))


class TestBaselineIO(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.json"
            baseline_of(GREEN).save(path)
            loaded = Baseline.load(path)
            self.assertEqual(sorted(loaded.cases), ["a", "b"])
            self.assertEqual(loaded.score, 1.0)

    def test_a_missing_baseline_explains_how_to_make_one(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(BaselineError) as ctx:
                Baseline.load(Path(d) / "nope.json")
            self.assertIn("tracebench accept", str(ctx.exception))

    def test_malformed_baselines_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.json"
            path.write_text("{not json")
            with self.assertRaises(BaselineError):
                Baseline.load(path)
            path.write_text(json.dumps({"cases": {"a": {"no_status": 1}}}))
            with self.assertRaises(BaselineError):
                Baseline.load(path)


if __name__ == "__main__":
    unittest.main()


class TestASkippedBaselineIsNotPermissionToFail(unittest.TestCase):
    """A baseline that recorded no verdict for a case.

    Baselines pick up `skipped` entries easily: a run cut short by `--budget`,
    or one where rubrics were never graded. The comparison loop used to bail out
    before comparing anything whenever either side was skipped, so such a case
    could fail or error on every run afterwards and the gate reported nothing.
    A gate going permanently blind on a case, by accident rather than by choice,
    is the quietest way for this tool to stop doing its job.
    """

    BASE = [("a", PASS, 1.0, 1.0), ("gap", SKIPPED, 0.0, 1.0)]

    def test_a_failure_against_a_skipped_baseline_fails_the_gate(self):
        report = compare(
            baseline_of(self.BASE),
            run_with([("a", PASS, 1.0, 1.0), ("gap", FAIL, 0.0, 1.0)]),
        )
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.regressions], ["gap"])
        self.assertNotIn("gap", [d.case_id for d in report.not_graded])
        self.assertIn("recorded no verdict", report.reasons[0])

    def test_an_error_against_a_skipped_baseline_fails_the_gate(self):
        report = compare(
            baseline_of(self.BASE),
            run_with([("a", PASS, 1.0, 1.0), ("gap", ERROR, 0.0, 1.0)]),
        )
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.regressions], ["gap"])

    def test_a_flaky_case_against_a_skipped_baseline_fails_the_gate(self):
        """Flaky fails the gate everywhere else; excluding it here would leave
        the same hole half open."""
        report = compare(
            baseline_of(self.BASE),
            run_with([("a", PASS, 1.0, 1.0), ("gap", FLAKY, 0.67, 1.0)]),
        )
        self.assertFalse(report.ok)
        self.assertEqual([d.case_id for d in report.regressions], ["gap"])

    def test_it_survives_the_aggregate_guard_being_switched_off(self):
        """The ratchet must carry this on its own. The mutation check taught
        that a finding which only ever appears alongside the score guard is a
        finding nobody has actually verified."""
        report = compare(
            baseline_of(self.BASE),
            run_with([("a", PASS, 1.0, 1.0), ("gap", FAIL, 0.0, 1.0)]),
            GateConfig(score_epsilon=1.0),
        )
        self.assertFalse(report.ok)
        self.assertFalse([r for r in report.reasons if "score fell" in r])

    def test_a_pass_against_a_skipped_baseline_is_not_a_regression(self):
        """The correction must not overshoot: going from no verdict to passing
        is the direction you want."""
        report = compare(
            baseline_of(self.BASE),
            run_with([("a", PASS, 1.0, 1.0), ("gap", PASS, 1.0, 1.0)]),
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.regressions, [])
        self.assertEqual([d.case_id for d in report.not_graded], ["gap"])

    def test_a_case_ungraded_now_is_still_only_not_graded(self):
        """The other direction is left alone deliberately. A case ungraded in
        *this* run is refused by the run's own ungraded_rubrics count, which is
        what --allow-ungraded consciously waives; it is not the gate's to
        re-decide from the baseline side."""
        report = compare(
            baseline_of([("a", PASS, 1.0, 1.0), ("b", PASS, 1.0, 1.0)]),
            run_with([("a", PASS, 1.0, 1.0), ("b", SKIPPED, 0.0, 1.0)]),
        )
        self.assertEqual([d.case_id for d in report.not_graded], ["b"])
        self.assertEqual(report.regressions, [])
