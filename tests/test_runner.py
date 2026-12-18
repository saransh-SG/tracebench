import unittest

from tracebench.judge import Judge
from tracebench.models import ERROR, FAIL, FLAKY, PASS, SKIPPED, Usage
from tracebench.providers.mock import MockProvider
from tracebench.runner import RunConfig, Runner
from tracebench.suite import JudgeConfig, parse_suite
from tests.helpers import JUDGE_FAIL, JUDGE_PASS, CountingProvider, DeadProvider, ExplodingAgent, FixedAgent, trace_with


def suite_of(cases, **kw):
    raw = {"name": "s", "target": "m:A", "cases": cases}
    raw.update(kw)
    return parse_suite(raw)


SIMPLE = [{"id": "a", "prompt": "p", "expect": {"policy": {"always_calls": ["search_items"]}}}]


def run(agent, suite, *, judge=None, **cfg):
    return Runner(suite, agent, CountingProvider(), judge=judge, config=RunConfig(**cfg)).run()


class TestStatusCollapsing(unittest.TestCase):
    def test_all_samples_passing(self):
        agent = FixedAgent(default=trace_with([("search_items", {})]))
        result = run(agent, suite_of(SIMPLE), samples=3)
        self.assertEqual(result.cases[0].status, PASS)
        self.assertEqual(result.cases[0].pass_rate, 1.0)
        self.assertEqual(result.score, 1.0)

    def test_no_samples_passing(self):
        agent = FixedAgent(default=trace_with([("propose_update", {})]))
        result = run(agent, suite_of(SIMPLE), samples=2)
        self.assertEqual(result.cases[0].status, FAIL)
        self.assertEqual(result.score, 0.0)

    def test_disagreement_is_reported_as_flaky_not_rounded(self):
        agent = FixedAgent(
            traces={0: trace_with([("search_items", {})]), 1: trace_with([("propose_update", {})])},
            default=trace_with([("search_items", {})]),
        )
        result = run(agent, suite_of(SIMPLE), samples=3)
        case = result.cases[0]
        self.assertEqual(case.status, FLAKY)
        self.assertAlmostEqual(case.pass_rate, 2 / 3)
        self.assertEqual(result.score, 0.0, "a flaky case must not count as a pass")

    def test_a_raising_agent_is_reported_not_propagated(self):
        result = run(ExplodingAgent(), suite_of(SIMPLE), samples=1)
        self.assertEqual(result.cases[0].status, ERROR)
        self.assertIn("the agent is broken", result.cases[0].first_failure.detail)

    def test_weights_shape_the_score(self):
        cases = [
            {"id": "heavy", "prompt": "p", "weight": 3, "expect": {"policy": {"always_calls": ["x"]}}},
            {"id": "light", "prompt": "p", "weight": 1},
        ]
        agent = FixedAgent(default=trace_with([]))
        result = run(agent, suite_of(cases), samples=1)
        self.assertEqual(result.score, 0.25)

    def test_per_case_sample_override(self):
        cases = [{"id": "a", "prompt": "p", "samples": 5}]
        agent = FixedAgent(default=trace_with([]))
        result = run(agent, suite_of(cases), samples=1)
        self.assertEqual(len(result.cases[0].samples), 5)


class TestJudging(unittest.TestCase):
    RUBRIC = [{"id": "a", "prompt": "p", "expect": {"response": {"rubric": "says something"}}}]

    def judge(self, text, **cfg):
        return Judge(MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": text}}]}), JudgeConfig(**cfg))

    def test_a_failing_rubric_fails_the_case(self):
        agent = FixedAgent(default=trace_with(text="hello"))
        result = run(agent, suite_of(self.RUBRIC), judge=self.judge(JUDGE_FAIL, samples=1))
        self.assertEqual(result.cases[0].status, FAIL)
        self.assertEqual(result.cases[0].first_failure.tier, 2)

    def test_the_judge_is_not_called_when_cheaper_tiers_already_failed(self):
        cases = [{"id": "a", "prompt": "p",
                  "expect": {"policy": {"always_calls": ["search_items"]}, "response": {"rubric": "r"}}}]
        provider = MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": JUDGE_PASS}}]})
        judge = Judge(provider, JudgeConfig(samples=3))
        result = run(FixedAgent(default=trace_with([])), suite_of(cases), judge=judge)
        self.assertEqual(result.cases[0].status, FAIL)
        self.assertEqual(provider.calls_served, 0, "no judge call should be spent on an already-failed case")

    def test_an_unreachable_judge_degrades_the_run_rather_than_failing_it(self):
        judge = Judge(DeadProvider(), JudgeConfig(samples=2))
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.RUBRIC), judge=judge)
        self.assertEqual(result.cases[0].status, SKIPPED)
        self.assertTrue(result.degraded)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(len(result.cases), 1)

    def test_skipped_cases_leave_the_denominator(self):
        cases = self.RUBRIC + [{"id": "b", "prompt": "p"}]
        judge = Judge(DeadProvider(), JudgeConfig(samples=1))
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(cases), judge=judge)
        self.assertEqual(result.score, 1.0, "the one gradable case passed")
        self.assertEqual(len(result.skipped), 1)

    def test_switching_judging_off_does_not_pass_the_rubric(self):
        """The false green this harness shipped with.

        With judging off, a case carrying a rubric recorded the rubric as
        ok=True and scored as a pass -- so a regression only a rubric can catch
        came back as a clean run with a perfect score. An ungraded rubric is
        now not graded, which is not the same as passed.
        """
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.RUBRIC), judge_enabled=False)
        self.assertEqual(result.cases[0].status, SKIPPED)
        self.assertEqual(result.ungraded_rubrics, 1)
        self.assertEqual(result.score, 0.0)
        check = result.cases[0].samples[0].checks[-1]
        self.assertFalse(check.ok)
        self.assertIn("NOT GRADED", check.label)

    def test_an_explicit_deterministic_only_run_is_labelled_as_such(self):
        result = run(
            FixedAgent(default=trace_with(text="hi")),
            suite_of(self.RUBRIC),
            judge_enabled=False,
            deterministic_only=True,
        )
        self.assertTrue(result.deterministic_only)
        self.assertEqual(result.ungraded_rubrics, 1)
        self.assertFalse(result.degraded, "a deliberate omission is not an outage")
        self.assertIn("deterministic-only", result.cases[0].samples[0].checks[-1].detail)

    def test_an_unreachable_judge_is_an_outage_not_a_choice(self):
        judge = Judge(DeadProvider(), JudgeConfig(samples=1))
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.RUBRIC), judge=judge)
        self.assertEqual(result.ungraded_rubrics, 1)
        self.assertTrue(result.degraded)
        self.assertFalse(result.deterministic_only)

    def test_judge_tokens_count_towards_the_run(self):
        """Judge calls are model calls. Omitting them understated spend and let
        them run past --budget unchecked."""
        provider = MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": JUDGE_PASS}}]})
        judge = Judge(provider, JudgeConfig(samples=3))
        agent = FixedAgent(default=trace_with(text="hi"))
        with_judge = run(agent, suite_of(self.RUBRIC), judge=judge, samples=1)
        without = run(agent, suite_of([{"id": "a", "prompt": "p"}]), samples=1)
        self.assertEqual(with_judge.usage.requests - without.usage.requests, 3)


class TestBudget(unittest.TestCase):
    def test_a_run_stops_and_marks_itself_incomplete(self):
        heavy = trace_with([])
        heavy.usage = Usage(input_tokens=400, output_tokens=100, requests=1)
        cases = [{"id": f"c{i}", "prompt": "p"} for i in range(8)]
        result = Runner(
            suite_of(cases),
            FixedAgent(default=heavy),
            CountingProvider(),
            config=RunConfig(samples=1, concurrency=1, budget_tokens=1000),
        ).run()
        self.assertTrue(result.budget_exceeded)
        self.assertTrue(result.skipped, "cases past the cap must be skipped, not reported as passes")
        self.assertLess(len(result.passed), len(cases))


class TestConcurrency(unittest.TestCase):
    def test_results_match_the_serial_run(self):
        agent = FixedAgent(default=trace_with([("search_items", {})]))
        serial = run(agent, suite_of(SIMPLE * 1), samples=4, concurrency=1)
        parallel = run(agent, suite_of(SIMPLE * 1), samples=4, concurrency=8)
        self.assertEqual(serial.cases[0].status, parallel.cases[0].status)
        self.assertEqual([s.sample for s in parallel.cases[0].samples], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()


class TestADeterministicVerdictSurvivesAnUngradedRubric(unittest.TestCase):
    """Free, certain evidence must not be erased by a check that never ran.

    The ungraded-rubric branch overwrote the sample's status unconditionally, so
    a case that had already failed tier 0 -- a wrong tool call, deterministic
    and free -- came back as SKIPPED under --deterministic-only. The finding
    disappeared, and with --allow-ungraded the gate then passed the run. This is
    the same mistake as the original false green, pointed the other way: there
    it called an ungraded rubric a pass, here it called a hard failure
    ungraded.
    """

    # Carries both a deterministic assertion and a rubric.
    BOTH = [
        {
            "id": "a",
            "prompt": "p",
            "expect": {
                "policy": {"always_calls": ["search_items"]},
                "response": {"rubric": "the reply says the change was staged, not applied"},
            },
        }
    ]

    def _judge(self, reply=JUDGE_PASS):
        return Judge(
            MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": reply}}]}),
            JudgeConfig(samples=1),
        )

    def test_a_deterministic_failure_is_still_a_failure(self):
        # No tool calls at all, so always_calls fails before any rubric matters.
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.BOTH), judge_enabled=False)
        self.assertEqual(result.cases[0].status, FAIL)

    def test_a_deterministic_error_is_still_an_error(self):
        result = run(ExplodingAgent(), suite_of(self.BOTH), judge_enabled=False)
        self.assertEqual(result.cases[0].status, ERROR)

    def test_it_is_not_counted_as_an_ungraded_rubric(self):
        """Tier 2 is gated on the cheap tiers passing, so this rubric was never
        going to be graded in a full run either. Counting it would make the gate
        refuse the run for a grading gap that does not exist, and would hide the
        real reason behind a bookkeeping complaint."""
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.BOTH), judge_enabled=False)
        self.assertEqual(result.ungraded_rubrics, 0)

    def test_no_not_graded_check_is_invented_for_it(self):
        result = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.BOTH), judge_enabled=False)
        labels = [c.label for c in result.cases[0].samples[0].checks]
        self.assertNotIn("rubric (NOT GRADED)", labels)

    def test_an_ungraded_run_agrees_with_a_judged_one_on_this_case(self):
        """The invariant worth holding: for a case that fails deterministically,
        turning rubric grading off changes nothing at all."""
        agent_args = (FixedAgent(default=trace_with(text="hi")), suite_of(self.BOTH))
        judged = run(*agent_args, judge=self._judge())
        ungraded = run(FixedAgent(default=trace_with(text="hi")), suite_of(self.BOTH), judge_enabled=False)
        self.assertEqual(judged.cases[0].status, FAIL)
        self.assertEqual(judged.cases[0].status, ungraded.cases[0].status)
        self.assertEqual(judged.ungraded_rubrics, ungraded.ungraded_rubrics)

    def test_a_passing_case_still_reports_its_rubric_as_ungraded(self):
        """The guard is narrow: a sample that cleared the cheap tiers has a
        rubric that genuinely should have run, and that still must not pass."""
        passing = [
            {
                "id": "a",
                "prompt": "p",
                "expect": {
                    "policy": {"always_calls": ["search_items"]},
                    "response": {"rubric": "the reply says the change was staged"},
                },
            }
        ]
        result = run(
            FixedAgent(default=trace_with([("search_items", {})], text="hi")),
            suite_of(passing),
            judge_enabled=False,
        )
        self.assertEqual(result.cases[0].status, SKIPPED)
        self.assertEqual(result.ungraded_rubrics, 1)
