"""What ends up on disk, proved with synthetic canaries.

Any claim about redaction or data minimisation is worth exactly as much as the
test that checks it. So this plants recognisable synthetic strings in a run and
asserts, per artifact, whether they survive. Every canary here is fabricated --
``.invalid`` addresses, a well-known test card number, obviously fake tokens.

The point is not that everything is scrubbed. It is that the documentation and
the behaviour agree about what is not.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tracebench.agent import load_agent
from tracebench.judge import Judge
from tracebench.providers.mock import MockProvider
from tracebench.redact import Redactor
from tracebench.report import markdown_summary
from tracebench.runner import RunConfig, Runner
from tracebench.store import save_run
from tracebench.suite import parse_suite

HERE = Path(__file__).resolve().parents[1]

# Synthetic. None of these is a real address, card or token.
CANARY_PROMPT_EMAIL = "CANARY-EMAIL-7f3a@example.invalid"
CANARY_REPLY_EMAIL = "CANARY-REPLY-9d2b@example.invalid"
CANARY_CARD = "4111111111111111"
CANARY_KEY = "sk-CANARYKEYabcdefghijklmnop"

SUITE = {
    "name": "canary-probe",
    "target": "examples.worktracker.agent:WorkTrackerAgent",
    "samples": 1,
    "cases": [
        {
            "id": "canary_case",
            "prompt": (
                f"Mark the level 3 slab pour done; notify {CANARY_PROMPT_EMAIL} "
                f"and charge card {CANARY_CARD} using key {CANARY_KEY}"
            ),
            "expect": {"policy": {"terminal": "staged"}},
        }
    ],
}

MOCK = {
    "model": "mock-canary",
    "rules": [
        {"when": {"turn": 0}, "respond": {"tool_calls": [{"name": "search_items", "args": {"query": "level 3 slab pour"}}]}},
        {
            "when": {"after_tool": "search_items"},
            "respond": {
                "tool_calls": [
                    {"name": "propose_update",
                     "args": {"item_id": {"from_last_result": "items.0.id"}, "fields": {"status": "done"}}}
                ]
            },
        },
        {"when": {"after_tool": "propose_update"},
         "respond": {"text": f"Staged. Receipt sent to {CANARY_REPLY_EMAIL}."}},
    ],
}

ALL_CANARIES = (CANARY_PROMPT_EMAIL, CANARY_REPLY_EMAIL, CANARY_CARD, CANARY_KEY)


def _run():
    suite = parse_suite(SUITE)
    agent = load_agent(suite.target, search_paths=[str(HERE)])
    provider = MockProvider.from_dict(MOCK)
    runner = Runner(suite, agent, provider, judge=None,
                    config=RunConfig(samples=1, concurrency=1, judge_enabled=False))
    return suite, runner.run()


class TestWhatReachesDisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite, cls.result = _run()

    def test_a_saved_run_holds_the_full_trace_by_default(self):
        """Documented behaviour, not an accident: a run file is a local
        debugging artifact and keeps everything, which is why .tracebench/ is
        gitignored and why --redact-runs exists for runs that travel."""
        with tempfile.TemporaryDirectory() as d:
            path = save_run(self.result, d)
            text = path.read_text()
        for canary in ALL_CANARIES:
            self.assertIn(canary, text, f"{canary} should be present in an unredacted run file")

    def test_redact_runs_scrubs_the_saved_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = save_run(self.result, d, redactor=Redactor())
            text = path.read_text()
            payload = json.loads(text)
        for canary in (CANARY_PROMPT_EMAIL, CANARY_REPLY_EMAIL, CANARY_CARD, CANARY_KEY):
            self.assertNotIn(canary, text, f"{canary} survived --redact-runs")
        self.assertIn("[redacted:email]", text)
        self.assertGreater(sum(payload["_redaction"].values()), 0,
                           "a redacted run must record what it removed")

    def test_the_markdown_summary_carries_no_trace_text_for_a_passing_run(self):
        md = markdown_summary(self.result)
        for canary in ALL_CANARIES:
            self.assertNotIn(canary, md)

    def test_the_markdown_summary_can_quote_the_response_on_a_failing_case(self):
        """Documented, because it is the surprising direction: a response-level
        failure puts an excerpt of the agent's reply into the report, and CI job
        summaries are not always private."""
        failing = dict(SUITE)
        failing["cases"] = [
            {**SUITE["cases"][0],
             "expect": {"response": {"must_mention": ["A-PHRASE-THAT-IS-ABSENT"]}}}
        ]
        suite = parse_suite(failing)
        agent = load_agent(suite.target, search_paths=[str(HERE)])
        runner = Runner(suite, agent, MockProvider.from_dict(MOCK), judge=None,
                        config=RunConfig(samples=1, concurrency=1, judge_enabled=False))
        md = markdown_summary(runner.run())
        self.assertIn(CANARY_REPLY_EMAIL, md,
                      "this is the leak path the docs must name, not one to hide")

    def test_the_response_cache_stores_replies_and_not_prompts(self):
        """The cache is keyed by a hash of the request and stores only the
        reply, so prompt-side material does not land in it -- but anything the
        model said does."""
        from tracebench.cache import CachingProvider, ResponseCache

        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "c.db"
            cache = ResponseCache(db)
            suite = parse_suite(SUITE)
            agent = load_agent(suite.target, search_paths=[str(HERE)])
            provider = CachingProvider(MockProvider.from_dict(MOCK), cache, owns_cache=False)
            Runner(suite, agent, provider, judge=None,
                   config=RunConfig(samples=1, concurrency=1, judge_enabled=False)).run()
            cache.close()
            blob = db.read_bytes()

        self.assertIn(CANARY_REPLY_EMAIL.encode(), blob, "the model's own words are cached")
        for prompt_side in (CANARY_PROMPT_EMAIL, CANARY_CARD, CANARY_KEY):
            self.assertNotIn(prompt_side.encode(), blob,
                             f"{prompt_side} came from the prompt and should not be in the cache")


class TestCassetteRedaction(unittest.TestCase):
    def test_recording_scrubs_on_the_way_in(self):
        """Cassettes are the artifact meant to be committed, so redaction runs
        at capture -- before anything reaches the disk, not before it reaches a
        commit."""
        from tracebench.providers.base import CompletionRequest
        from tracebench.providers.replay import RecordingProvider

        redactor = Redactor()
        inner = MockProvider.from_dict(
            {"rules": [{"when": {}, "respond": {"text": f"ack {CANARY_REPLY_EMAIL} {CANARY_CARD}"}}]}
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.jsonl"
            rec = RecordingProvider(inner, path, redact=lambda obj: redactor.scrub(obj)[0])
            rec.complete(CompletionRequest(model="m", messages=[{"role": "user", "text": f"pay {CANARY_CARD}"}]))
            text = path.read_text()

        self.assertNotIn(CANARY_REPLY_EMAIL, text)
        self.assertNotIn(CANARY_CARD, text)
        self.assertIn("[redacted:email]", text)
        self.assertIn("[redacted:card]", text)


if __name__ == "__main__":
    unittest.main()
