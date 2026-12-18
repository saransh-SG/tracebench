"""Where runs and baselines live on disk.

Runs go in ``.tracebench/`` (gitignored, local history). Baselines sit next to
the suite they describe and are *meant* to be committed -- a baseline is a
claim about how the agent behaves, so it belongs in review alongside the code
that changed it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .models import RunResult

WORKDIR = ".tracebench"


def workdir(root: str | Path = ".") -> Path:
    p = Path(root) / WORKDIR
    p.mkdir(parents=True, exist_ok=True)
    return p


def runs_dir(root: str | Path = ".") -> Path:
    p = workdir(root) / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_path(root: str | Path = ".") -> Path:
    return workdir(root) / "cache.db"


def default_baseline_path(suite_path: str | Path) -> Path:
    """``suite.yaml`` -> ``suite.baseline.json``, beside the suite."""
    p = Path(suite_path)
    return p.with_name(p.stem + ".baseline.json")


def save_run(
    run: RunResult,
    root: str | Path = ".",
    include_traces: bool = True,
    redactor=None,
) -> Path:
    """Write a run to ``.tracebench/runs/``.

    With ``include_traces`` (the default) the file holds the full trace of every
    sample: the prompt, every tool call and argument, every tool result, and the
    agent's final text, verbatim. That is deliberate -- it is what makes a
    failure diagnosable afterwards -- and it is why ``.tracebench/`` is
    gitignored. Pass a ``redactor`` when the file is going to leave the machine.
    """
    path = runs_dir(root) / f"{int(run.started_at)}-{run.run_id}.json"
    payload = run.to_dict(include_traces=include_traces)
    if redactor is not None:
        payload, report = redactor.scrub(payload)
        payload["_redaction"] = report.counts
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    latest = runs_dir(root) / "latest.json"
    # A copy, not a symlink: CI checkouts and Windows both handle files better.
    latest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def load_run_dict(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no run file at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def list_runs(root: str | Path = ".") -> list[Path]:
    return sorted(
        (p for p in runs_dir(root).glob("*.json") if p.name != "latest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
