import unittest

from tracebench.judge import Judge, ParseFailure, parse_verdict
from tracebench.models import Trace
from tracebench.providers.mock import MockProvider
from tracebench.suite import JudgeConfig
from tests.helpers import JUDGE_FAIL, JUDGE_PASS, DeadProvider


def judge_with(rules, **cfg):
    return Judge(MockProvider.from_dict({"rules": rules}), JudgeConfig(**cfg))


class TestParseVerdict(unittest.TestCase):
    def test_accepts_fenced_and_prefixed_json(self):
        self.assertEqual(parse_verdict('```json\n' + JUDGE_PASS + '\n```').verdict, "pass")
        self.assertEqual(parse_verdict("Here you go: " + JUDGE_FAIL).verdict, "fail")

    def test_normalises_verdict_synonyms(self):
        for raw, want in [("passed", "pass"), ("yes", "pass"), ("FAILED", "fail"), ("no", "fail")]:
            self.assertEqual(parse_verdict('{"verdict": "%s"}' % raw).verdict, want)

    def test_clamps_confidence(self):
        self.assertEqual(parse_verdict('{"verdict":"pass","confidence":7}').confidence, 1.0)
        self.assertEqual(parse_verdict('{"verdict":"pass","confidence":"x"}').confidence, 0.0)

    def test_refuses_to_guess(self):
        for bad in ["", "   ", "no json at all", '{"verdict": "maybe"}', "[1,2]"]:
            with self.assertRaises(ParseFailure):
                parse_verdict(bad)


class TestVoting(unittest.TestCase):
    SPLIT_JURY = [
        {"when": {"sample": [0, 1]}, "respond": {"text": JUDGE_PASS}},
        {"when": {}, "respond": {"text": JUDGE_FAIL}},
    ]

    def test_a_split_jury_is_carried_by_the_majority(self):
        j = judge_with(self.SPLIT_JURY, samples=3, threshold=0.6)
        v = j.grade("r", "p", Trace("c", final_text="x"))
        self.assertTrue(v.ok)
        self.assertEqual((v.pass_votes, v.total_votes), (2, 3))
        self.assertAlmostEqual(v.agreement, 2 / 3)

    def test_threshold_is_an_exact_fraction_not_a_rounded_one(self):
        """0.67 is strictly greater than 2/3, so at three samples it demands
        unanimity. Pinned deliberately: writing 0.67 and meaning "two of three"
        is the obvious mistake, and silently rounding it would hide which
        rubrics a run actually enforced."""
        j = judge_with(self.SPLIT_JURY, samples=3, threshold=0.67)
        self.assertFalse(j.grade("r", "p", Trace("c", final_text="x")).ok)

    def test_a_stricter_threshold_rejects_the_same_split(self):
        j = judge_with(self.SPLIT_JURY, samples=3, threshold=0.9)
        self.assertFalse(j.grade("r", "p", Trace("c", final_text="x")).ok)

    def test_unanimity(self):
        j = judge_with([{"when": {}, "respond": {"text": JUDGE_PASS}}], samples=3, threshold=0.67)
        v = j.grade("r", "p", Trace("c", final_text="x"))
        self.assertEqual((v.pass_votes, v.total_votes), (3, 3))
        self.assertIn("3/3", v.summary)

    def test_threshold_is_respected(self):
        j = judge_with([{"when": {}, "respond": {"text": JUDGE_FAIL}}], samples=3, threshold=0.67)
        v = j.grade("r", "p", Trace("c", final_text="x"))
        self.assertFalse(v.ok)
        self.assertIn("0/3", v.summary)

    def test_an_unparseable_reply_is_degradation_not_a_failure(self):
        j = judge_with([{"when": {}, "respond": {"text": "I think it is fine"}}], samples=2)
        v = j.grade("r", "p", Trace("c", final_text="x"))
        self.assertTrue(v.degraded)
        self.assertFalse(v.ok)

    def test_a_dead_provider_degrades_rather_than_failing_the_case(self):
        j = Judge(DeadProvider(), JudgeConfig(samples=3))
        v = j.grade("r", "p", Trace("c", final_text="x"))
        self.assertTrue(v.degraded)
        self.assertIn("provider is down", v.error)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.judge = judge_with(
            [
                {"when": {"prompt_contains": ["staged"]}, "respond": {"text": JUDGE_PASS}},
                {"when": {}, "respond": {"text": JUDGE_FAIL}},
            ],
            samples=1,
            gold_min_agreement=0.8,
        )

    def test_perfect_agreement_is_trustworthy(self):
        result = self.judge.calibrate(
            [
                {"rubric": "r", "response": "it is staged", "label": "pass"},
                {"rubric": "r", "response": "it is saved", "label": "fail"},
            ]
        )
        self.assertEqual(result["agreement"], 1.0)
        self.assertTrue(result["trustworthy"])

    def test_disagreements_are_returned_in_full(self):
        result = self.judge.calibrate(
            [
                {"rubric": "r", "response": "it is staged", "label": "fail"},
                {"rubric": "r", "response": "it is staged", "label": "pass"},
            ]
        )
        self.assertEqual(result["agreement"], 0.5)
        self.assertFalse(result["trustworthy"])
        self.assertEqual(result["disagreements"][0]["human"], "fail")
        self.assertEqual(result["disagreements"][0]["judge"], "pass")

    def test_a_bad_label_is_an_authoring_error(self):
        with self.assertRaises(ValueError):
            self.judge.calibrate([{"rubric": "r", "response": "x", "label": "probably"}])


if __name__ == "__main__":
    unittest.main()
