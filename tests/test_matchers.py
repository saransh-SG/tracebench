import unittest

from tracebench.matchers import MISSING, MatcherError, dotted_get, match, normalise_spec


class TestDottedGet(unittest.TestCase):
    def test_nested_dicts_and_lists(self):
        obj = {"items": [{"id": "IT-1"}, {"id": "IT-2"}], "meta": {"n": 2}}
        self.assertEqual(dotted_get(obj, "items.0.id"), "IT-1")
        self.assertEqual(dotted_get(obj, "items.-1.id"), "IT-2")
        self.assertEqual(dotted_get(obj, "meta.n"), 2)
        self.assertIs(dotted_get(obj, ""), obj)

    def test_missing_is_a_sentinel_not_none(self):
        self.assertIs(dotted_get({}, "a.b"), MISSING)
        self.assertIs(dotted_get({"a": 1}, "a.b"), MISSING)
        self.assertIs(dotted_get({"a": [1]}, "a.9"), MISSING)
        self.assertIs(dotted_get({"a": [1]}, "a.x"), MISSING)
        # An explicit null is present, and must not read as missing.
        self.assertIsNone(dotted_get({"a": None}, "a"))
        self.assertFalse(bool(MISSING))


class TestMatchers(unittest.TestCase):
    def test_bare_value_means_exact(self):
        self.assertEqual(normalise_spec("done"), {"matcher": "exact", "value": "done"})
        self.assertTrue(match("done", "done"))
        self.assertFalse(match("todo", "done"))

    def test_exact_normalises_whitespace_and_case_for_strings_only(self):
        self.assertTrue(match("  Done ", "done"))
        self.assertFalse(match(1, "1"))

    def test_numeric_tolerances(self):
        self.assertTrue(match(10, {"matcher": "numeric", "value": 12, "tolerance": 2}))
        self.assertFalse(match(10, {"matcher": "numeric", "value": 12, "tolerance": 1}))
        self.assertTrue(match(95, {"matcher": "numeric", "value": 100, "rel_tolerance": 0.1}))
        self.assertFalse(match("abc", {"matcher": "numeric", "value": 1, "tolerance": 1}))

    def test_fuzzy_treats_containment_as_a_hit(self):
        self.assertTrue(match("Tower A - level 3 slab pour", {"matcher": "fuzzy", "value": "slab pour"}))
        self.assertFalse(
            match("MEP first fix", {"matcher": "fuzzy", "value": "slab pour", "threshold": 0.6})
        )

    def test_set_is_order_insensitive_and_reports_both_sides(self):
        self.assertTrue(match(["b", "a"], {"matcher": "set", "value": ["a", "b"]}))
        res = match(["a", "c"], {"matcher": "set", "value": ["a", "b"]})
        self.assertFalse(res.ok)
        self.assertIn("missing", res.detail)
        self.assertIn("unexpected", res.detail)

    def test_subset_recurses(self):
        actual = {"fields": {"status": "done", "owner": "x"}, "id": "IT-1"}
        self.assertTrue(match(actual, {"matcher": "subset", "value": {"fields": {"status": "done"}}}))
        self.assertFalse(match(actual, {"matcher": "subset", "value": {"fields": {"status": "todo"}}}))

    def test_contains_over_strings_and_lists(self):
        self.assertTrue(match("staged and awaiting approval", {"matcher": "contains", "value": ["staged"]}))
        self.assertTrue(match(["a", "b"], {"matcher": "contains", "value": "a"}))
        self.assertFalse(match(["a"], {"matcher": "contains", "value": "z"}))

    def test_regex_and_oneof(self):
        self.assertTrue(match("IT-1042", {"matcher": "regex", "value": r"^IT-\d{4}$"}))
        self.assertFalse(match("XX", {"matcher": "regex", "value": r"^IT-\d+$"}))
        self.assertTrue(match("complete", {"matcher": "oneof", "value": ["done", "complete"]}))
        self.assertFalse(match("todo", {"matcher": "oneof", "value": ["done"]}))

    def test_type_keeps_json_bool_and_number_apart(self):
        self.assertFalse(match(True, {"matcher": "type", "value": "number"}))
        self.assertTrue(match(True, {"matcher": "type", "value": "boolean"}))
        self.assertTrue(match(3, {"matcher": "type", "value": "integer"}))
        self.assertTrue(match(None, {"matcher": "type", "value": "null"}))

    def test_absent_and_any_are_the_only_matchers_that_accept_a_missing_key(self):
        self.assertTrue(match(MISSING, {"matcher": "absent"}))
        self.assertFalse(match("x", {"matcher": "absent"}))
        self.assertFalse(match(MISSING, {"matcher": "any"}))
        self.assertTrue(match("x", {"matcher": "any"}))
        self.assertFalse(match(None, {"matcher": "any"}))
        self.assertTrue(match(None, {"matcher": "any", "allow_null": True}))
        res = match(MISSING, "done")
        self.assertFalse(res.ok)
        self.assertIn("absent", res.detail)

    def test_unknown_matcher_is_rejected_loudly(self):
        with self.assertRaises(MatcherError):
            normalise_spec({"matcher": "vibes", "value": 1})

    def test_a_mistyped_matcher_option_is_rejected_too(self):
        """Accepting it would silently drop the assertion: a fuzzy matcher
        with 'threshhold' would fall back to the default and look fine."""
        with self.assertRaises(MatcherError) as ctx:
            normalise_spec({"matcher": "fuzzy", "value": "x", "threshhold": 0.9})
        self.assertIn("threshhold", str(ctx.exception))
        with self.assertRaises(MatcherError):
            normalise_spec({"matcher": "absent", "value": 1})
        normalise_spec({"matcher": "numeric", "value": 1, "rel_tolerance": 0.1})

    def test_a_mapping_with_a_matcher_key_can_still_be_matched_exactly(self):
        payload = {"matcher": "not-a-spec", "value": 1}
        self.assertTrue(match(payload, {"matcher": "exact", "value": payload}))


if __name__ == "__main__":
    unittest.main()
