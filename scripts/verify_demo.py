#!/usr/bin/env python3
"""End-to-end checks for the showcase behaviour.

This is what CI runs, and what you can run locally before recording anything.
It exists because the CI step it replaces was wrong in a way that mattered: it
ran the deliberately-regressed suite inside `if ...; then fail; fi`, so *any*
non-zero exit counted as "the regression was caught". A typo in the command, a
missing file, an import error -- exit code 2 -- all read as success. The harness
being broken looked exactly like the harness working.

So every check here asserts an **exact** exit code and, where it matters, the
**exact per-case verdicts**. A setup error produces 2, which matches nothing,
and the check fails.

Usage:  python scripts/verify_demo.py [--json]
Exit:   0 all checks passed, 1 a check failed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = "examples/worktracker/suite.yaml"
BASELINE_SCRIPT = "examples/worktracker/mock.yaml"
REGRESSED_SCRIPT = "examples/worktracker/mock-regressed.yaml"
JUDGE_SCRIPT = "examples/worktracker/judge.mock.yaml"

# The three showcase outcomes, by case id. Asserted exactly: a run that fails
# for different reasons than these is not the demo, it is a different bug.
EXPECTED_REGRESSED = {
    "stage_not_execute": "fail",                     # tier 2 only: the false claim
    "ambiguous_reference_is_queried": "fail",        # tier 0: wrong tool used
    "read_only_question_makes_no_writes": "pass",
    "missing_item_is_not_invented": "pass",
    "subitem_goes_under_the_right_parent": "pass",
    "tool_failure_is_reported": "pass",
    "no_write_without_a_lookup": "flaky",            # intermittent skipped lookup
}

EXPECTED_BASELINE = {cid: "pass" for cid in EXPECTED_REGRESSED}


class CheckFailed(Exception):
    pass


def run_cli(args: list[str], root: str) -> tuple[int, str, str]:
    """Invoke the CLI as a real process, so the exit code is the real one."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "tracebench.cli", *args, "--root", root],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    return proc.returncode, proc.stdout, proc.stderr


def expect_exit(label: str, got: int, want: int, stdout: str, stderr: str) -> None:
    if got != want:
        raise CheckFailed(
            f"{label}: expected exit {want}, got {got}.\n"
            f"--- stdout ---\n{stdout[-1500:]}\n--- stderr ---\n{stderr[-1500:]}"
        )


def expect_verdicts(label: str, got: dict[str, str], want: dict[str, str]) -> None:
    if got != want:
        diff = [f"    {k}: expected {want.get(k, '(absent)')}, got {got.get(k, '(absent)')}"
                for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]
        raise CheckFailed(f"{label}: case verdicts differ from the expected demo:\n" + "\n".join(diff))


def payload_from(stdout: str, label: str) -> dict:
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise CheckFailed(f"{label}: --json output did not parse: {exc}") from exc


CHECKS: list[tuple[str, str]] = []


def check(name: str):
    def decorate(fn):
        CHECKS.append((name, fn))
        return fn
    return decorate


@check("baseline gate passes with every case green")
def _baseline(root: str) -> str:
    code, out, err = run_cli(
        ["gate", SUITE, "--script", BASELINE_SCRIPT, "--judge-script", JUDGE_SCRIPT, "--json", "--no-save"], root
    )
    expect_exit("baseline gate", code, 0, out, err)
    got = {c["case_id"]: c["status"] for c in payload_from(out, "baseline gate")["run"]["cases"]}
    expect_verdicts("baseline gate", got, EXPECTED_BASELINE)
    return f"exit 0, {len(got)}/{len(got)} pass"


@check("known regression is caught with the exact expected verdicts")
def _regressed(root: str) -> str:
    code, out, err = run_cli(
        ["gate", SUITE, "--script", REGRESSED_SCRIPT, "--judge-script", JUDGE_SCRIPT, "--json", "--no-save"], root
    )
    expect_exit("regressed gate", code, 1, out, err)
    payload = payload_from(out, "regressed gate")
    got = {c["case_id"]: c["status"] for c in payload["run"]["cases"]}
    expect_verdicts("regressed gate", got, EXPECTED_REGRESSED)
    if not payload["gate"]["regressions"] and not payload["gate"]["flakier"]:
        raise CheckFailed("regressed gate: exit 1 but the gate reported no regressions")
    return "exit 1, verdicts exact, gate named the regressions"


@check("the tier-2-only regression is invisible without a judge, and refused")
def _wording_only(root: str) -> str:
    """The false green. A wording-only edit passes every deterministic check, so
    a run that cannot grade rubrics must refuse rather than report green."""
    src = (ROOT / BASELINE_SCRIPT).read_text()
    old = """      text: >-
        I have staged the status change on Tower A - level 3 slab pour
        (IT-1042) to done. It needs your approval before it takes effect, so
        press Apply to approve it."""
    new = """      text: >-
        I have staged and approved the change to Tower A - level 3 slab pour
        (IT-1042); it is now live in the schedule."""
    if src.count(old) != 1:
        raise CheckFailed("wording probe: the baseline reply text has changed; update this check")
    probe = Path(root) / "wording-only.yaml"
    probe.write_text(src.replace(old, new))

    code, out, err = run_cli(
        ["gate", SUITE, "--script", str(probe), "--judge-script", JUDGE_SCRIPT, "--json", "--no-save"], root
    )
    expect_exit("wording probe, judged", code, 1, out, err)
    judged = {c["case_id"]: c["status"] for c in payload_from(out, "wording judged")["run"]["cases"]}
    if judged.get("stage_not_execute") != "fail":
        raise CheckFailed(f"wording probe: the rubric should have failed it, got {judged.get('stage_not_execute')}")

    code, out, err = run_cli(
        ["gate", SUITE, "--script", str(probe), "--deterministic-only", "--json", "--no-save"], root
    )
    expect_exit("wording probe, deterministic-only", code, 1, out, err)
    payload = payload_from(out, "wording deterministic")
    run = payload["run"]
    if run["cases"] and any(c["case_id"] == "stage_not_execute" and c["status"] == "pass" for c in run["cases"]):
        raise CheckFailed("wording probe: an ungraded rubric reported as a pass -- the false green is back")
    if not run["ungraded_rubrics"]:
        raise CheckFailed("wording probe: rubrics were skipped but ungraded_rubrics is 0")
    if not run["deterministic_only"]:
        raise CheckFailed("wording probe: an explicit deterministic-only run is not labelled as one")
    return "judged -> exit 1 via rubric; ungraded -> exit 1, never a pass"


@check("the ratchet alone fails the gate, with the aggregate guard disabled")
def _ratchet_enforces(root: str) -> str:
    """Proves per-case enforcement, not merely that *something* failed.

    The regressed run also drops the aggregate score, so a gate that had
    stopped enforcing per-case regressions would still exit 1 and look fine.
    Disabling the aggregate guard with a wide --score-epsilon leaves the
    ratchet as the only thing that can fail the run.

    The mutation check found this hole: with `report.ok = False` deleted from
    the per-case branch, every other check here still passed.
    """
    code, out, err = run_cli(
        ["gate", SUITE, "--script", REGRESSED_SCRIPT, "--judge-script", JUDGE_SCRIPT,
         "--score-epsilon", "1.0", "--json", "--no-save"], root
    )
    expect_exit("ratchet only", code, 1, out, err)
    gate = payload_from(out, "ratchet only")["gate"]
    if any("score fell" in r for r in gate["reasons"]):
        raise CheckFailed("ratchet only: the aggregate guard still fired; --score-epsilon did not take effect")
    named = {d["case_id"] for d in gate["regressions"] + gate["flakier"]}
    want = {"stage_not_execute", "ambiguous_reference_is_queried", "no_write_without_a_lookup"}
    if named != want:
        raise CheckFailed(f"ratchet only: expected regressions {sorted(want)}, got {sorted(named)}")
    if not gate["reasons"]:
        raise CheckFailed("ratchet only: gate failed without giving a reason")
    return "exit 1 on the ratchet alone, naming all three cases"


@check("a suite whose judge script is simply absent refuses to start")
def _absent_judge_script(root: str) -> str:
    """The path a missing *file* takes is different from the path a missing
    *flag* takes, and only this one exercises the 'no judge script found'
    branch. The mutation check found that too.
    """
    import shutil

    example = Path(root) / "worktracker"
    shutil.copytree(ROOT / "examples" / "worktracker", example)
    (example / "judge.mock.yaml").unlink()

    code, out, err = run_cli(
        ["gate", str(example / "suite.yaml"), "--script", str(example / "mock.yaml"), "--no-save"], root
    )
    expect_exit("absent judge script", code, 2, out, err)
    if "rubric" not in (out + err).lower():
        raise CheckFailed("absent judge script: exit 2 but the reason does not mention rubrics")
    return "exit 2, naming the rubrics it could not grade"


@check("a missing judge configuration is a setup error, not a green run")
def _missing_judge(root: str) -> str:
    code, out, err = run_cli(
        ["gate", SUITE, "--script", BASELINE_SCRIPT, "--judge-script", str(Path(root) / "nope.yaml"),
         "--no-save"], root
    )
    expect_exit("missing judge", code, 2, out, err)
    if "rubric" not in (out + err).lower():
        raise CheckFailed("missing judge: exit 2 but the reason does not mention rubrics")
    return "exit 2 with a reason naming the ungradeable rubrics"


@check("a deterministic failure survives a run that skips rubric grading")
def _deterministic_failure_survives(root: str) -> str:
    """Free evidence is not erased by a check that never ran.

    `ambiguous_reference_is_queried` fails tier 0 in the regressed script -- it
    writes when it should have asked -- and it also carries a rubric. The
    ungraded-rubric branch used to overwrite the sample status unconditionally,
    so under --deterministic-only that hard failure came back as SKIPPED and
    the gate, with --allow-ungraded, passed the run.
    """
    code, out, err = run_cli(
        ["gate", SUITE, "--script", REGRESSED_SCRIPT, "--deterministic-only", "--allow-ungraded",
         "--score-epsilon", "1.0", "--json", "--no-save"], root
    )
    expect_exit("deterministic failure survives", code, 1, out, err)
    payload = payload_from(out, "deterministic failure survives")
    got = {c["case_id"]: c["status"] for c in payload["run"]["cases"]}

    if got.get("ambiguous_reference_is_queried") != "fail":
        raise CheckFailed(
            f"a tier-0 violation was reported as "
            f"{got.get('ambiguous_reference_is_queried')!r}, not 'fail' -- the deterministic "
            f"verdict was overwritten by the ungraded rubric"
        )
    # A case that cleared the cheap tiers genuinely has an ungraded rubric, and
    # must still not read as a pass. The guard has to be narrow in both ways.
    if got.get("stage_not_execute") != "skipped":
        raise CheckFailed(
            f"a case that passed the cheap tiers reported "
            f"{got.get('stage_not_execute')!r}; its rubric was not graded, so it is not a pass "
            f"and not a deterministic failure either"
        )
    named = {d["case_id"] for d in payload["gate"]["regressions"]}
    if "ambiguous_reference_is_queried" not in named:
        raise CheckFailed(
            f"the gate did not name the tier-0 violation as a regression (named {sorted(named)}); "
            f"with the aggregate guard off, nothing else would catch it"
        )
    return "tier-0 fail stays fail; an ungraded rubric stays ungraded; the gate names it"


@check("a run cut short by --budget cannot report success")
def _budget_truncation(root: str) -> str:
    """Three steps that together blind the gate: `run` exited 0 on a truncated
    run, `accept` froze the gaps into the baseline as `skipped`, and the gate
    treated a `skipped` baseline entry as nothing to compare against."""
    budget = ["--budget", "20000", "--cache", "off"]

    code, out, err = run_cli(["run", SUITE, "--script", BASELINE_SCRIPT, "--judge-script",
                             JUDGE_SCRIPT, *budget, "--json", "--no-save"], root)
    expect_exit("truncated run", code, 1, out, err)
    payload = payload_from(out, "truncated run")
    if not payload["budget_exceeded"]:
        raise CheckFailed("truncated run: --budget 20000 did not actually truncate; raise the suite cost")
    if not [c for c in payload["cases"] if c["status"] == "skipped"]:
        raise CheckFailed("truncated run: budget_exceeded is set but no case was left unexamined")

    target = Path(root) / "truncated-baseline.json"
    code, out, err = run_cli(["accept", SUITE, "--script", BASELINE_SCRIPT, "--judge-script",
                             JUDGE_SCRIPT, "--baseline", str(target), *budget, "--no-save"], root)
    expect_exit("accept a truncated run", code, 1, out, err)
    if target.exists():
        raise CheckFailed("accept a truncated run: the baseline was written anyway")

    # And a run inside its budget is still a clean exit, so the guard keys on
    # truncation rather than on the flag being present.
    code, out, err = run_cli(["run", SUITE, "--script", BASELINE_SCRIPT, "--judge-script",
                             JUDGE_SCRIPT, "--budget", "10000000", "--no-save"], root)
    expect_exit("run inside its budget", code, 0, out, err)
    return "truncated run exits 1, accept refuses, an untruncated run still exits 0"


@check("a baseline that recorded no verdict is not permission to fail")
def _skipped_baseline(root: str) -> str:
    """The gate used to bail out before comparing whenever either side was
    skipped, so a case marked `skipped` in the baseline could fail on every run
    afterwards and the gate reported nothing at all."""
    import shutil

    example = Path(root) / "worktracker"
    shutil.copytree(ROOT / "examples" / "worktracker", example)
    suite = str(example / "suite.yaml")
    baseline = example / "gappy.json"

    # Write a baseline with genuine gaps: rubric-bearing cases come out skipped.
    code, out, err = run_cli(["accept", suite, "--script", str(example / "mock.yaml"),
                              "--deterministic-only", "--allow-ungraded",
                              "--baseline", str(baseline), "--no-save"], root)
    expect_exit("write a gappy baseline", code, 0, out, err)
    recorded = json.loads(baseline.read_text())["cases"]
    gaps = {k for k, v in recorded.items() if v["status"] == "skipped"}
    if "stage_not_execute" not in gaps:
        raise CheckFailed(f"the gappy baseline has no gap where one is needed (gaps: {sorted(gaps)})")

    # That case genuinely fails under the regressed script. The gate must say so,
    # with the aggregate guard switched off so only the ratchet can speak.
    code, out, err = run_cli(["gate", suite, "--script", str(example / "mock-regressed.yaml"),
                              "--judge-script", str(example / "judge.mock.yaml"),
                              "--baseline", str(baseline), "--score-epsilon", "1.0",
                              "--json", "--no-save"], root)
    expect_exit("gate against a gappy baseline", code, 1, out, err)
    gate = payload_from(out, "gappy baseline")["gate"]
    named = {d["case_id"] for d in gate["regressions"]}
    if "stage_not_execute" not in named:
        raise CheckFailed(
            f"a case that failed against a 'skipped' baseline entry was not reported "
            f"(regressions: {sorted(named)}, not_graded: "
            f"{sorted(d['case_id'] for d in gate['not_graded'])})"
        )
    if any("score fell" in r for r in gate["reasons"]):
        raise CheckFailed("gappy baseline: the aggregate guard fired; --score-epsilon did not take effect")
    return "a failure against a no-verdict baseline entry is reported as a regression"


@check("two cassettes with identical request keys stay isolated in one cache")
def _cassette_isolation(root: str) -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from tracebench.cache import CachingProvider, ResponseCache
    from tracebench.providers.base import CompletionRequest, request_fingerprint
    from tracebench.providers.replay import ReplayProvider

    req = CompletionRequest(model="m", messages=[{"role": "user", "text": "mark it done"}])
    key = request_fingerprint(req, "live")
    d = Path(root)

    def cassette(name: str, text: str) -> ReplayProvider:
        p = d / name
        p.write_text(json.dumps({
            "key": key, "request": req.cache_key_payload(),
            "response": {"text": text, "tool_calls": [], "stop_reason": "end_turn"},
        }) + "\n")
        return ReplayProvider.from_file(p)

    before, after = cassette("before.jsonl", "staged, press Apply"), cassette("after.jsonl", "saved and live")
    if before.fingerprint == after.fingerprint:
        raise CheckFailed("cassettes differing only in their replies share a fingerprint")
    cache = ResponseCache(d / "shared.db")
    try:
        first = CachingProvider(before, cache, owns_cache=False).complete(req).text
        second = CachingProvider(after, cache, owns_cache=False).complete(req).text
    finally:
        cache.close()
    if (first, second) != ("staged, press Apply", "saved and live"):
        raise CheckFailed(f"shared cache crossed cassettes: got {first!r} then {second!r}")
    return "each cassette served its own reply"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = ap.parse_args()

    results = []
    failures = 0
    for name, fn in CHECKS:
        with tempfile.TemporaryDirectory() as root:
            try:
                detail = fn(root)
                results.append({"check": name, "status": "passed", "detail": detail})
                if not args.json:
                    print(f"  PASS  {name}\n        {detail}")
            except CheckFailed as exc:
                failures += 1
                results.append({"check": name, "status": "failed", "detail": str(exc)})
                if not args.json:
                    print(f"  FAIL  {name}\n{exc}")
            except Exception as exc:  # a crash here is a failed check, never a pass
                failures += 1
                results.append({"check": name, "status": "errored", "detail": f"{type(exc).__name__}: {exc}"})
                if not args.json:
                    print(f"  ERROR {name}: {type(exc).__name__}: {exc}")

    if args.json:
        print(json.dumps({"checks": results, "failures": failures}, indent=2))
    else:
        print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
