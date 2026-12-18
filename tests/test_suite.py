import unittest

from tracebench.suite import SuiteError, parse_suite

MINIMAL = {"name": "s", "target": "m:A", "cases": [{"id": "a", "prompt": "p"}]}


def with_cases(cases):
    return {"name": "s", "target": "m:A", "cases": cases}


class TestSuiteParsing(unittest.TestCase):
    def test_minimal_suite(self):
        s = parse_suite(MINIMAL)
        self.assertEqual(s.name, "s")
        self.assertEqual(len(s.cases), 1)
        self.assertEqual(s.cases[0].expect.trajectory.order, "subsequence")
        self.assertFalse(s.cases[0].needs_judge)

    def test_defaults_flow_into_cases_and_are_overridable(self):
        s = parse_suite(
            {
                "name": "s",
                "target": "m:A",
                "defaults": {"never_calls": ["apply_change"], "order": "strict"},
                "cases": [
                    {"id": "a", "prompt": "p"},
                    {"id": "b", "prompt": "p", "expect": {"policy": {"never_calls": ["other"]}}},
                ],
            }
        )
        self.assertEqual(s.cases[0].expect.policy.never_calls, ["apply_change"])
        self.assertEqual(s.cases[0].expect.trajectory.order, "strict")
        self.assertEqual(s.cases[1].expect.policy.never_calls, ["other"])

    def test_trajectory_shorthands(self):
        s = parse_suite(
            with_cases([{"id": "a", "prompt": "p", "expect": {"trajectory": ["search_items", {"tool": "x"}]}}])
        )
        self.assertEqual([c.tool for c in s.cases[0].expect.trajectory.calls], ["search_items", "x"])

    def test_rubric_marks_a_case_as_needing_a_judge(self):
        s = parse_suite(with_cases([{"id": "a", "prompt": "p", "expect": {"response": {"rubric": "r"}}}]))
        self.assertTrue(s.cases[0].needs_judge)

    def test_select_by_id_and_tag(self):
        s = parse_suite(
            with_cases(
                [
                    {"id": "a", "prompt": "p", "tags": ["safety"]},
                    {"id": "b", "prompt": "p", "tags": ["read"]},
                ]
            )
        )
        self.assertEqual([c.id for c in s.select(only=["a"])], ["a"])
        self.assertEqual([c.id for c in s.select(tags=["read"])], ["b"])
        self.assertEqual(s.select(only=["a"], tags=["read"]), [])
        with self.assertRaises(SuiteError):
            s.select(only=["nope"])


class TestSuiteValidation(unittest.TestCase):
    """A mistyped assertion must be an error. Silently ignoring one would make
    the harness report green while checking nothing."""

    def assertRejected(self, raw, fragment):
        with self.assertRaises(SuiteError) as ctx:
            parse_suite(raw)
        self.assertIn(fragment, str(ctx.exception))

    def test_unknown_keys(self):
        self.assertRejected(with_cases([{"id": "a", "prompt": "p", "expct": {}}]), "unknown key")
        self.assertRejected({"name": "s", "target": "m:A", "casez": []}, "unknown key")
        self.assertRejected(
            with_cases([{"id": "a", "prompt": "p", "expect": {"policy": {"nevercalls": []}}}]), "unknown key"
        )

    def test_structural_requirements(self):
        self.assertRejected({"name": "s", "target": "no-colon", "cases": [{"id": "a", "prompt": "p"}]}, "module.path")
        self.assertRejected({"name": "", "target": "m:A", "cases": [{"id": "a", "prompt": "p"}]}, "name")
        self.assertRejected({"name": "s", "target": "m:A", "cases": []}, "non-empty list")
        self.assertRejected(with_cases([{"id": "a"}]), "prompt")
        self.assertRejected(with_cases([{"id": "", "prompt": "p"}]), "id")

    def test_duplicate_case_ids_point_at_both(self):
        self.assertRejected(
            with_cases([{"id": "a", "prompt": "p"}, {"id": "a", "prompt": "q"}]), "duplicate case id"
        )

    def test_numeric_fields(self):
        self.assertRejected(with_cases([{"id": "a", "prompt": "p", "weight": 0}]), "positive")
        self.assertRejected(with_cases([{"id": "a", "prompt": "p", "weight": "big"}]), "positive")
        self.assertRejected(with_cases([{"id": "a", "prompt": "p", "samples": 0}]), ">= 1")
        self.assertRejected(
            with_cases([{"id": "a", "prompt": "p", "expect": {"policy": {"max_tool_calls": -1}}}]), "negative"
        )
        self.assertRejected(
            with_cases([{"id": "a", "prompt": "p", "expect": {"policy": {"max_tool_calls": True}}}]), "integer"
        )

    def test_bad_order_and_matcher(self):
        self.assertRejected(
            with_cases([{"id": "a", "prompt": "p", "expect": {"trajectory": {"order": "sideways"}}}]), "strict"
        )
        self.assertRejected(
            with_cases(
                [{"id": "a", "prompt": "p", "expect": {"trajectory": [{"tool": "t", "args": {"q": {"matcher": "nope"}}}]}}]
            ),
            "unknown matcher",
        )

    def test_judge_config_bounds(self):
        self.assertRejected({**MINIMAL, "judge": {"threshold": 2}}, "between 0 and 1")
        self.assertRejected({**MINIMAL, "judge": {"samples": 0}}, ">= 1")
        self.assertRejected({**MINIMAL, "judge": {"nope": 1}}, "unknown key")


class TestFingerprint(unittest.TestCase):
    def test_changing_an_assertion_changes_the_fingerprint(self):
        a = parse_suite(with_cases([{"id": "a", "prompt": "p", "expect": {"policy": {"terminal": "staged"}}}]))
        b = parse_suite(with_cases([{"id": "a", "prompt": "p", "expect": {"policy": {"terminal": "answered"}}}]))
        self.assertNotEqual(a.fingerprint, b.fingerprint)

    def test_editing_a_note_or_tag_does_not(self):
        a = parse_suite(with_cases([{"id": "a", "prompt": "p", "note": "one", "tags": ["x"]}]))
        b = parse_suite(with_cases([{"id": "a", "prompt": "p", "note": "two", "tags": ["y"]}]))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_case_order_does_not_matter(self):
        a = parse_suite(with_cases([{"id": "a", "prompt": "p"}, {"id": "b", "prompt": "q"}]))
        b = parse_suite(with_cases([{"id": "b", "prompt": "q"}, {"id": "a", "prompt": "p"}]))
        self.assertEqual(a.fingerprint, b.fingerprint)


if __name__ == "__main__":
    unittest.main()
