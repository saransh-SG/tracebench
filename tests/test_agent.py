import unittest

from tracebench.agent import AgentLoadError, load_agent, tool_loop
from tracebench.models import Usage
from tracebench.providers.mock import MockProvider
from tests.helpers import DeadProvider


def loop(rules, dispatch=None, **kw):
    provider = MockProvider.from_dict({"rules": rules})
    calls = []

    def default_dispatch(name, args):
        calls.append((name, args))
        return {"ok": True}, False

    trace = tool_loop(provider, prompt="p", dispatch=dispatch or default_dispatch, case_id="c", **kw)
    return trace, calls


SEARCH_THEN_SPEAK = [
    {"when": {"turn": 0}, "respond": {"tool_calls": [{"name": "search_items", "args": {"query": "x"}}]}},
    {"when": {}, "respond": {"text": "here you go"}},
]


class TestToolLoop(unittest.TestCase):
    def test_records_calls_results_and_the_final_answer(self):
        trace, calls = loop(SEARCH_THEN_SPEAK)
        self.assertEqual(trace.tool_names, ["search_items"])
        self.assertEqual(calls, [("search_items", {"query": "x"})])
        self.assertEqual(trace.final_text, "here you go")
        self.assertEqual(trace.terminal, "answered")
        self.assertIsNone(trace.error)
        self.assertEqual(len(trace.turns), 3)

    def test_the_prompt_is_kept_on_the_trace(self):
        """Without it a recorded run cannot be promoted back into a case, and
        a saved failure cannot be read without the suite beside it."""
        trace, _ = loop(SEARCH_THEN_SPEAK)
        self.assertEqual(trace.prompt, "p")
        self.assertEqual(trace.to_dict()["prompt"], "p")

    def test_usage_accumulates_across_turns(self):
        trace, _ = loop(SEARCH_THEN_SPEAK)
        self.assertEqual(trace.usage.requests, 2)
        self.assertGreater(trace.usage.input_tokens, 0)

    def test_a_tool_that_raises_becomes_a_tool_error_not_a_crash(self):
        def explode(name, args):
            raise ValueError("boom")

        trace, _ = loop(SEARCH_THEN_SPEAK, dispatch=explode)
        result = trace.results_for("search_items")[0]
        self.assertTrue(result.is_error)
        self.assertIn("ValueError: boom", str(result.content))
        self.assertIsNone(trace.error, "the run itself completed")

    def test_a_runaway_loop_ends_in_max_turns_rather_than_an_exception(self):
        forever = [{"when": {}, "respond": {"tool_calls": [{"name": "search_items", "args": {}}]}}]
        trace, calls = loop(forever, max_turns=3)
        self.assertEqual(trace.terminal, "max_turns")
        self.assertIsNone(trace.error)
        self.assertEqual(len(calls), 3)

    def test_a_dead_provider_is_recorded_on_the_trace(self):
        trace = tool_loop(DeadProvider(), prompt="p", dispatch=lambda n, a: ({}, False))
        self.assertEqual(trace.terminal, "provider_error")
        self.assertIn("provider is down", trace.error)

    def test_parallel_tool_calls_in_one_turn(self):
        rules = [
            {"when": {"turn": 0}, "respond": {"tool_calls": [{"name": "a"}, {"name": "b"}]}},
            {"when": {}, "respond": {"text": "done"}},
        ]
        trace, calls = loop(rules)
        self.assertEqual(trace.tool_names, ["a", "b"])
        self.assertEqual([c[0] for c in calls], ["a", "b"])


class TestLoadAgent(unittest.TestCase):
    def test_loads_a_class_by_path(self):
        agent = load_agent("examples.worktracker.agent:WorkTrackerAgent")
        self.assertEqual(agent.name, "worktracker")
        self.assertEqual(len(agent.tools), 5)

    def test_errors_name_the_problem(self):
        for target, fragment in [
            ("no-colon", "module.path"),
            ("no_such_module_at_all:A", "could not import"),
            ("examples.worktracker.agent:NotThere", "has no attribute"),
            ("examples.worktracker.agent:SYSTEM", "no 'run' method"),
        ]:
            with self.assertRaises(AgentLoadError) as ctx:
                load_agent(target)
            self.assertIn(fragment, str(ctx.exception), target)

    def test_search_paths_are_not_left_behind(self):
        import sys

        before = list(sys.path)
        load_agent("examples.worktracker.agent:WorkTrackerAgent", search_paths=["/tmp/tracebench-probe"])
        self.assertEqual(sys.path, before)


class TestUsage(unittest.TestCase):
    def test_addition_and_round_trip(self):
        total = Usage(1, 2, 1, 0) + Usage(10, 20, 1, 3)
        self.assertEqual((total.input_tokens, total.output_tokens, total.requests, total.cache_hits), (11, 22, 2, 3))
        self.assertEqual(Usage.from_dict(total.to_dict()).to_dict(), total.to_dict())
        self.assertEqual(Usage.from_dict(None).requests, 0)


if __name__ == "__main__":
    unittest.main()
