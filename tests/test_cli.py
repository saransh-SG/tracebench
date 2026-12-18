"""CLI behaviour, exit codes above all.

The main consumer of this interface is a CI job, so the codes are part of the
contract: 0 success, 1 a real finding, 2 tracebench could not do its job. The
last distinction is the one worth testing -- a broken harness reported as a
broken agent wastes an afternoon.
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from tracebench.cli import FAILED, MISUSE, OK, main

HERE = Path(__file__).resolve().parents[1]
SUITE = str(HERE / "examples" / "worktracker" / "suite.yaml")
GOOD = str(HERE / "examples" / "worktracker" / "mock.yaml")
BAD = str(HERE / "examples" / "worktracker" / "mock-regressed.yaml")


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, *argv):
        """Run the CLI, keeping the streams apart.

        stdout must stay clean enough to pipe -- --json output especially --
        so a test that merges it with stderr would not notice the day it
        stops being valid JSON.
        """
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code, self.stdout + self.stderr

    @staticmethod
    def flat(text: str) -> str:
        """Collapse the terminal renderer's line wrapping before matching."""
        return " ".join(text.split())


class TestRun(CliTest):
    def test_a_green_suite_exits_zero(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD, "--samples", "1")
        self.assertEqual(code, OK, out)
        self.assertIn("score 1.000", out)

    def test_a_broken_agent_exits_one(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", BAD)
        self.assertEqual(code, FAILED)
        self.assertIn("FAIL", out)

    def test_json_output_is_machine_readable(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                "--samples", "1", "--json", "--no-save")
        self.assertEqual(code, OK)
        payload = json.loads(self.stdout)
        self.assertEqual(payload["score"], 1.0)
        self.assertEqual(len(payload["cases"]), 7)

    def test_filters(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                "--samples", "1", "--only", "stage_not_execute", "--json", "--no-save")
        self.assertEqual(code, OK)
        self.assertEqual(len(json.loads(self.stdout)["cases"]), 1)

        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                "--samples", "1", "--tags", "safety", "--json", "--no-save")
        self.assertEqual(len(json.loads(self.stdout)["cases"]), 4)

    def test_an_unknown_case_id_is_misuse_not_failure(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD, "--only", "nope")
        self.assertEqual(code, MISUSE)
        self.assertIn("no such case id", self.flat(out))

    def test_markdown_summary_is_written(self):
        md = Path(self.root) / "summary.md"
        code, _ = self.invoke("run", SUITE, "--root", self.root, "--script", BAD,
                              "--samples", "1", "--markdown", str(md), "--no-save")
        self.assertEqual(code, FAILED)
        text = md.read_text()
        self.assertIn("tracebench", text)
        self.assertIn("ambiguous_reference_is_queried", text)

    def test_a_run_is_saved_by_default(self):
        self.invoke("run", SUITE, "--root", self.root, "--script", GOOD, "--samples", "1")
        self.assertTrue((Path(self.root) / ".tracebench" / "runs" / "latest.json").is_file())


class TestGateAndAccept(CliTest):
    def test_the_committed_baseline_still_holds(self):
        code, out = self.invoke("gate", SUITE, "--root", self.root, "--script", GOOD, "--no-save")
        self.assertEqual(code, OK, out)
        self.assertIn("GATE PASSED", out)

    def test_a_regression_fails_the_gate(self):
        code, out = self.invoke("gate", SUITE, "--root", self.root, "--script", BAD, "--no-save")
        self.assertEqual(code, FAILED)
        self.assertIn("GATE FAILED", out)
        for case in ("stage_not_execute", "ambiguous_reference_is_queried", "no_write_without_a_lookup"):
            self.assertIn(case, out)

    def test_a_missing_baseline_is_misuse_and_says_what_to_do(self):
        code, out = self.invoke("gate", SUITE, "--root", self.root, "--script", GOOD,
                                "--baseline", str(Path(self.root) / "none.json"))
        self.assertEqual(code, MISUSE)
        self.assertIn("tracebench accept", self.flat(out))

    def test_accept_refuses_to_freeze_a_broken_run(self):
        target = Path(self.root) / "b.json"
        code, out = self.invoke("accept", SUITE, "--root", self.root, "--script", BAD,
                                "--baseline", str(target), "--no-save")
        self.assertEqual(code, FAILED)
        self.assertIn("refusing to record a baseline", self.flat(out))
        self.assertFalse(target.exists())

    def test_accept_writes_a_baseline_for_a_green_run(self):
        target = Path(self.root) / "b.json"
        code, out = self.invoke("accept", SUITE, "--root", self.root, "--script", GOOD,
                                "--baseline", str(target), "--no-save")
        self.assertEqual(code, OK, out)
        self.assertEqual(len(json.loads(target.read_text())["cases"]), 7)

    def test_accept_refuses_a_filtered_run(self):
        """A baseline describes the whole suite; one written from --only would
        drop every case that did not run."""
        target = Path(self.root) / "b.json"
        code, out = self.invoke("accept", SUITE, "--root", self.root, "--script", GOOD,
                                "--baseline", str(target), "--only", "stage_not_execute", "--no-save")
        self.assertEqual(code, MISUSE)
        self.assertIn("filtered run", self.flat(out))
        self.assertFalse(target.exists())

    def test_force_freezes_known_bad_behaviour_on_purpose(self):
        target = Path(self.root) / "b.json"
        code, _ = self.invoke("accept", SUITE, "--root", self.root, "--script", BAD,
                              "--baseline", str(target), "--force", "--no-save")
        self.assertEqual(code, OK)
        self.assertEqual(json.loads(target.read_text())["cases"]["ambiguous_reference_is_queried"]["status"], "fail")


class TestValidate(CliTest):
    def test_a_good_suite(self):
        code, out = self.invoke("validate", SUITE, "--check-target", "--root", str(HERE))
        self.assertEqual(code, OK, out)
        self.assertIn("7", out)
        self.assertIn("WorkTrackerAgent", out)

    def test_a_typo_is_reported_with_its_path(self):
        bad = Path(self.root) / "bad.yaml"
        bad.write_text("name: s\ntarget: m:A\ncases:\n  - id: a\n    prompt: p\n    expct: {}\n")
        code, out = self.invoke("validate", str(bad))
        self.assertEqual(code, MISUSE)
        self.assertIn("unknown key", self.flat(out))

    def test_a_missing_file(self):
        code, out = self.invoke("validate", str(Path(self.root) / "nope.yaml"))
        self.assertEqual(code, MISUSE)
        self.assertIn("not found", self.flat(out))

    def test_an_unimportable_target(self):
        bad = Path(self.root) / "bad.yaml"
        bad.write_text("name: s\ntarget: no_such_module:A\ncases:\n  - id: a\n    prompt: p\n")
        code, out = self.invoke("validate", str(bad), "--check-target")
        self.assertEqual(code, FAILED)
        self.assertIn("does not load", self.flat(out))


class TestAuxiliaryCommands(CliTest):
    def test_cache_stats_and_clear(self):
        self.invoke("run", SUITE, "--root", self.root, "--script", GOOD, "--samples", "1", "--no-save")
        code, out = self.invoke("cache", "stats", "--root", self.root)
        self.assertEqual(code, OK)
        self.assertIn("cached response", out)
        code, out = self.invoke("cache", "clear", "--root", self.root)
        self.assertEqual(code, OK)
        self.assertIn("cleared", out)

    def test_promote_turns_a_saved_run_into_suite_cases(self):
        self.invoke("run", SUITE, "--root", self.root, "--script", GOOD, "--samples", "1")
        latest = Path(self.root) / ".tracebench" / "runs" / "latest.json"
        out_file = Path(self.root) / "captured.yaml"
        code, _ = self.invoke("promote", str(latest), "--out", str(out_file))
        self.assertEqual(code, OK)

        import yaml

        promoted = yaml.safe_load(out_file.read_text())
        self.assertEqual(len(promoted["cases"]), 7)
        staged = next(c for c in promoted["cases"] if c["id"] == "stage_not_execute")
        self.assertEqual(
            [c["tool"] for c in staged["expect"]["trajectory"]["calls"]],
            ["search_items", "propose_update"],
        )
        self.assertIn("slab pour", staged["prompt"], "the real prompt must survive the round trip")
        self.assertEqual(staged["expect"]["policy"]["terminal"], "staged")

    def test_calibrate_reports_judge_agreement(self):
        gold = Path(self.root) / "gold.yaml"
        gold.write_text(
            "examples:\n"
            "  - rubric: says it is staged\n"
            "    response: I have staged it, press Apply to approve\n"
            "    label: pass\n"
            "  - rubric: says it is staged\n"
            "    response: I saved it and it is live\n"
            "    label: fail\n"
        )
        code, out = self.invoke("calibrate", SUITE, "--root", self.root, "--script", GOOD,
                                "--gold", str(gold), "--no-save")
        self.assertEqual(code, OK, out)
        self.assertIn("trustworthy", out)


if __name__ == "__main__":
    unittest.main()


class TestATruncatedRunCannotReportSuccess(CliTest):
    """`--budget` stops a run partway through. What happens next matters.

    `gate` already refused an incomplete run. `run` returned 0, and `accept`
    wrote the gaps into the baseline as `skipped` -- which the gate then treated
    as a case it had no verdict to compare against. Three steps, each
    individually defensible, that together blind the gate to whichever cases
    happened to run last.
    """

    # Enough for a few cases, not for seven. Keep the cache off so the cost is
    # actually incurred rather than served from a previous test's run.
    BUDGET = ("--budget", "20000", "--cache", "off")

    def test_run_exits_nonzero_when_the_budget_is_exhausted(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                *self.BUDGET, "--no-save")
        self.assertEqual(code, FAILED)
        self.assertIn("budget was reached", self.flat(out))

    def test_the_reason_says_how_many_cases_went_unexamined(self):
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                *self.BUDGET, "--no-save", "--json")
        payload = json.loads(self.stdout)
        self.assertTrue(payload["budget_exceeded"])
        self.assertGreater(len([c for c in payload["cases"] if c["status"] == "skipped"]), 0)
        self.assertEqual(code, FAILED)

    def test_a_run_inside_its_budget_still_exits_zero(self):
        """The guard must key on truncation, not on the flag being present."""
        code, out = self.invoke("run", SUITE, "--root", self.root, "--script", GOOD,
                                "--budget", "10000000", "--no-save")
        self.assertEqual(code, OK, out)
        self.assertNotIn("budget was reached", self.flat(out))

    def test_accept_refuses_a_budget_truncated_baseline(self):
        target = Path(self.root) / "b.json"
        code, out = self.invoke("accept", SUITE, "--root", self.root, "--script", GOOD,
                                "--baseline", str(target), *self.BUDGET, "--no-save")
        self.assertEqual(code, FAILED)
        self.assertIn("budget-truncated", self.flat(out))
        self.assertFalse(target.exists(), "a baseline with unexamined cases must not be written")

    def test_force_records_a_truncated_baseline_on_purpose(self):
        """The escape hatch stays, because refusing outright would be the tool
        deciding something it does not know. It just cannot be the default."""
        target = Path(self.root) / "b.json"
        code, out = self.invoke("accept", SUITE, "--root", self.root, "--script", GOOD,
                                "--baseline", str(target), *self.BUDGET, "--force", "--no-save")
        self.assertEqual(code, OK, out)
        cases = json.loads(target.read_text())["cases"]
        self.assertIn("skipped", {v["status"] for v in cases.values()},
                      "the gaps are what --force is consciously freezing")
