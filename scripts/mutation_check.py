#!/usr/bin/env python3
"""Does the verifier actually catch anything?

A test suite that cannot fail is the failure mode nobody looks for. This takes
a throwaway copy of the tree, reintroduces each bug the audit found -- one at a
time -- and asserts that ``scripts/verify_demo.py`` goes red for every one.

A mutation that *survives* is the interesting result: it means the check that
was supposed to guard that behaviour does not.

Each mutation is an exact string replacement and is asserted to apply, so this
fails loudly rather than silently testing nothing if the source moves.

Usage:  python scripts/mutation_check.py [--json]
Exit:   0 every mutation was caught, 1 at least one survived.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (name, relative path, exact text to find, replacement, what it breaks)
MUTATIONS: list[tuple[str, str, str, str, str]] = [
    (
        "ungraded-rubric-passes-again",
        "src/tracebench/runner.py",
        '''            verdict.status = SKIPPED
            verdict.checks.append(
                Check(tier=2, kind="rubric", label="rubric (NOT GRADED)", ok=False, detail=why)
            )''',
        '''            verdict.checks.append(
                Check(tier=2, kind="rubric", label="rubric (not graded)", ok=True, detail=why)
            )''',
        "the false green: a rubric that never ran scores as a pass",
    ),
    (
        "replay-fingerprint-ignores-replies",
        "src/tracebench/providers/replay.py",
        '''        digest = hashlib.sha256()
        for key in sorted(entries):
            digest.update(key.encode())
            digest.update(b"\\x00")
            digest.update(
                json.dumps(entries[key].get("response"), sort_keys=True, default=str).encode()
            )
            digest.update(b"\\x1e")
        self._fingerprint = digest.hexdigest()[:16]''',
        '''        self._fingerprint = hashlib.sha256("|".join(sorted(entries)).encode()).hexdigest()[:16]''',
        "two cassettes with the same questions collide in a shared cache",
    ),
    (
        "gate-ignores-per-case-regressions",
        "src/tracebench/gate.py",
        '''        if now < then:
            report.regressions.append(delta)
            report.ok = False''',
        '''        if now < then:
            report.regressions.append(delta)''',
        "the ratchet stops ratcheting; only the aggregate is enforced",
    ),
    (
        "judge-config-missing-warns-instead-of-failing",
        "src/tracebench/cli.py",
        '''            raise ProviderError(
                f"{n} case(s) in this suite carry a rubric, but no judge script was found. "''',
        '''            return None
            raise ProviderError(
                f"{n} case(s) in this suite carry a rubric, but no judge script was found. "''',
        "a suite with rubrics runs ungraded instead of refusing to start",
    ),
    (
        "deterministic-failure-erased-by-ungraded-rubric",
        "src/tracebench/runner.py",
        "        elif case.needs_judge and status == PASS and not (self.config.judge_enabled and self.judge):",
        "        elif case.needs_judge and not (self.config.judge_enabled and self.judge):",
        "a tier-0 violation is overwritten with SKIPPED, so the finding disappears",
    ),
    (
        "truncated-run-reports-success",
        "src/tracebench/cli.py",
        "    return FAILED if (bad or run.ungraded_rubrics or run.budget_exceeded) else OK",
        "    return FAILED if (bad or run.ungraded_rubrics) else OK",
        "a run that examined only some of its cases exits 0",
    ),
    (
        "accept-freezes-a-truncated-baseline",
        "src/tracebench/cli.py",
        "    if run.budget_exceeded and not args.force:",
        "    if False:",
        "unexamined cases are frozen into the baseline as 'skipped'",
    ),
    (
        "skipped-baseline-entry-cannot-fail",
        "src/tracebench/gate.py",
        "        if before == SKIPPED and case.status not in (PASS, SKIPPED):",
        "        if False:",
        "a case the baseline never graded can fail on every run and never be reported",
    ),
]


def copy_tree(dest: Path) -> None:
    shutil.copytree(
        ROOT, dest,
        ignore=shutil.ignore_patterns(".git", ".tracebench", "__pycache__", "*.pyc", ".venv", "damco-review"),
    )


def verifier_passes(tree: Path) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src") + os.pathsep + str(tree)
    proc = subprocess.run(
        [sys.executable, "scripts/verify_demo.py"],
        cwd=tree, env=env, capture_output=True, text=True, timeout=600,
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-800:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    results = []
    survived = 0
    for name, rel, old, new, breaks in MUTATIONS:
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            copy_tree(tree)
            target = tree / rel
            text = target.read_text()
            if text.count(old) != 1:
                results.append({"mutation": name, "status": "not-applied",
                                "detail": f"the anchor text appears {text.count(old)} times in {rel}; "
                                          f"update scripts/mutation_check.py"})
                survived += 1
                if not args.json:
                    print(f"  STALE {name}: anchor not found in {rel} -- this check is testing nothing")
                continue
            target.write_text(text.replace(old, new))

            passed, output = verifier_passes(tree)
            if passed:
                survived += 1
                results.append({"mutation": name, "status": "SURVIVED", "breaks": breaks, "detail": output})
                if not args.json:
                    print(f"  SURVIVED {name}\n        nothing caught: {breaks}")
            else:
                results.append({"mutation": name, "status": "caught", "breaks": breaks})
                if not args.json:
                    print(f"  caught   {name}\n        would have broken: {breaks}")

    if args.json:
        print(json.dumps({"mutations": results, "survived": survived}, indent=2))
    else:
        print(f"\n{len(MUTATIONS) - survived}/{len(MUTATIONS)} mutations caught")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
