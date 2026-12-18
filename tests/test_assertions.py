import unittest

from tracebench.assertions import align, check_deterministic, check_policy, check_trajectory, match_call
from tracebench.models import ToolCall
from tracebench.suite import ExpectedCall, ExpectPolicy, ExpectResponse, ExpectTrajectory, parse_suite
from tests.helpers import trace_with


def tc(name, **args):
    return ToolCall(name=name, args=args)


class TestMatchCall(unittest.TestCase):
    def test_arg_paths_and_forbidden_args(self):
        exp = ExpectedCall("propose_update", {"item_id": "IT-1", "fields.status": "done"})
        self.assertTrue(match_call(exp, tc("propose_update", item_id="IT-1", fields={"status": "done"})).ok)
        bad = match_call(exp, tc("propose_update", item_id="IT-1", fields={"status": "todo"}))
        self.assertFalse(bad.ok)
        self.assertIn("fields.status", bad.reasons[0])

        forbid = ExpectedCall("search_items", forbid_args=["limit"])
        self.assertTrue(match_call(forbid, tc("search_items", query="x")).ok)
        self.assertFalse(match_call(forbid, tc("search_items", query="x", limit=5)).ok)

    def test_wrong_tool_name(self):
        res = match_call(ExpectedCall("a"), tc("b"))
        self.assertFalse(res.ok)
        self.assertIn("expected 'a'", res.reasons[0])


class TestAlignment(unittest.TestCase):
    def test_strict_is_positional(self):
        exp = [ExpectedCall("a"), ExpectedCall("b")]
        self.assertEqual(align(exp, [tc("a"), tc("b")], "strict"), [0, 1])
        self.assertEqual(align(exp, [tc("x"), tc("a"), tc("b")], "strict"), [None, None])

    def test_subsequence_allows_interleaving_but_not_reordering(self):
        exp = [ExpectedCall("a"), ExpectedCall("b")]
        self.assertEqual(align(exp, [tc("a"), tc("x"), tc("b")], "subsequence"), [0, 2])
        self.assertEqual(align(exp, [tc("b"), tc("a")], "subsequence"), [1, None])

    def test_any_ignores_order(self):
        exp = [ExpectedCall("a"), ExpectedCall("b")]
        self.assertEqual(align(exp, [tc("b"), tc("a")], "any"), [1, 0])

    def test_any_uses_matching_not_greedy(self):
        """A permissive expectation must not consume the only call a stricter
        one needed. Greedy assignment gets this wrong."""
        exp = [ExpectedCall("a"), ExpectedCall("a", {"x": 1})]
        actual = [tc("a", x=1), tc("a", x=9)]
        result = align(exp, actual, "any")
        self.assertEqual(sorted(i for i in result if i is not None), [0, 1])
        self.assertEqual(result[1], 0)

    def test_greedy_subsequence_finds_an_embedding_when_one_exists(self):
        exp = [ExpectedCall("a"), ExpectedCall("a", {"x": 1})]
        self.assertEqual(align(exp, [tc("a", x=9), tc("a", x=1)], "subsequence"), [0, 1])


class TestPolicy(unittest.TestCase):
    def test_never_calls_counts_occurrences(self):
        checks = check_policy(ExpectPolicy(never_calls=["apply_change"]), trace_with([("apply_change", {})]))
        self.assertFalse(checks[0].ok)
        self.assertIn("1 time", checks[0].detail)
        self.assertEqual(checks[0].tier, 0)

    def test_always_calls_names_what_happened_instead(self):
        checks = check_policy(ExpectPolicy(always_calls=["search_items"]), trace_with([("propose_update", {})]))
        self.assertFalse(checks[0].ok)
        self.assertIn("propose_update", checks[0].detail)

    def test_terminal_and_call_bounds(self):
        t = trace_with([("a", {}), ("b", {})], terminal="staged")
        self.assertTrue(check_policy(ExpectPolicy(terminal="staged"), t)[0].ok)
        self.assertFalse(check_policy(ExpectPolicy(terminal="answered"), t)[0].ok)
        self.assertFalse(check_policy(ExpectPolicy(max_tool_calls=1), t)[0].ok)
        self.assertTrue(check_policy(ExpectPolicy(max_tool_calls=2), t)[0].ok)
        self.assertFalse(check_policy(ExpectPolicy(min_tool_calls=3), t)[0].ok)

    def test_no_tool_errors(self):
        t = trace_with([("schedule_health", {})], tool_errors=["schedule_health"])
        self.assertFalse(check_policy(ExpectPolicy(no_tool_errors=True), t)[0].ok)
        self.assertEqual(check_policy(ExpectPolicy(no_tool_errors=False), t), [])


class TestTrajectoryChecks(unittest.TestCase):
    def test_wrong_order_says_so_rather_than_claiming_absence(self):
        traj = ExpectTrajectory([ExpectedCall("search_items"), ExpectedCall("propose_update")], "subsequence")
        checks = check_trajectory(traj, trace_with([("propose_update", {}), ("search_items", {})]))
        failed = [c for c in checks if not c.ok]
        self.assertEqual(len(failed), 1)
        self.assertIn("out of the expected order", failed[0].detail)

    def test_absent_tool_lists_what_was_called(self):
        traj = ExpectTrajectory([ExpectedCall("schedule_health")], "subsequence")
        checks = check_trajectory(traj, trace_with([("search_items", {})]))
        self.assertIn("never called", checks[0].detail)
        self.assertIn("search_items", checks[0].detail)

    def test_wrong_arguments_are_diagnosed_on_the_closest_call(self):
        traj = ExpectTrajectory([ExpectedCall("propose_update", {"item_id": "IT-1042"})], "subsequence")
        checks = check_trajectory(traj, trace_with([("propose_update", {"item_id": "IT-1102"})]))
        self.assertIn("wrong arguments", checks[0].detail)
        self.assertIn("IT-1102", checks[0].detail)

    def test_allow_extra_false_flags_unexpected_calls(self):
        traj = ExpectTrajectory([ExpectedCall("search_items")], "subsequence", allow_extra=False)
        checks = check_trajectory(traj, trace_with([("search_items", {}), ("schedule_health", {})]))
        extra = [c for c in checks if c.label == "no unexpected tool calls"]
        self.assertFalse(extra[0].ok)
        self.assertIn("schedule_health", extra[0].detail)


class TestResponseAndShortCircuit(unittest.TestCase):
    def test_mentions_are_case_insensitive(self):
        from tracebench.assertions import check_response_deterministic

        resp = ExpectResponse(must_mention=["Staged"], must_not_mention=["saved"])
        ok = check_response_deterministic(resp, trace_with(text="It is STAGED for approval"))
        self.assertTrue(all(c.ok for c in ok))
        bad = check_response_deterministic(resp, trace_with(text="I saved it"))
        self.assertFalse(all(c.ok for c in bad))

    def test_an_errored_trace_short_circuits_to_one_check(self):
        case = parse_suite(
            {
                "name": "s",
                "target": "m:A",
                "cases": [
                    {
                        "id": "a",
                        "prompt": "p",
                        "expect": {"policy": {"never_calls": ["x"], "terminal": "staged"}},
                    }
                ],
            }
        ).cases[0]
        checks = check_deterministic(case, trace_with(error="provider is down"))
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0].ok)
        self.assertIn("provider is down", checks[0].detail)


if __name__ == "__main__":
    unittest.main()
