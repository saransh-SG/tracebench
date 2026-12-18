"""Command line interface.

Exit codes are part of the contract, because the main consumer is CI:

* ``0`` -- everything asked for succeeded.
* ``1`` -- the suite or the gate found a real problem.
* ``2`` -- tracebench could not do its job: a bad flag, an unparseable suite,
  a missing agent. Kept distinct from ``1`` so a broken harness is never
  mistaken for a broken agent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from rich.console import Console

from . import __version__
from .agent import AgentLoadError, load_agent
from .cache import CachingProvider, ResponseCache
from .gate import Baseline, BaselineError, GateConfig, compare
from .judge import Judge
from .models import FAIL, ERROR, FLAKY
from .providers.base import Provider, ProviderError
from .providers.mock import MockProvider, MockScriptError
from .providers.replay import CassetteError, RecordingProvider, ReplayProvider
from .redact import Redactor
from .report import markdown_summary, render_gate, render_run
from .runner import RunConfig, Runner
from .store import cache_path, default_baseline_path, load_run_dict, save_run
from .suite import Suite, SuiteError, load_suite

OK, FAILED, MISUSE = 0, 1, 2
console = Console()
err_console = Console(stderr=True)


# --- shared wiring ----------------------------------------------------------


def _resolve_script(args, suite: Suite, flag: str, default_name: str) -> str:
    """Use the explicit flag, else a conventionally-named file beside the suite."""
    given = getattr(args, flag, "")
    if given:
        return given
    guess = Path(suite.path).parent / default_name
    return str(guess) if guess.is_file() else ""


def _build_provider(args, suite: Suite) -> Provider:
    kind = (args.provider or suite.provider or "mock").lower()
    if kind == "mock":
        script = _resolve_script(args, suite, "script", "mock.yaml")
        if not script:
            raise ProviderError(
                "the mock provider needs a script: pass --script, or put mock.yaml "
                f"next to {suite.path}"
            )
        return MockProvider.from_file(script, model=args.model or suite.model)
    if kind == "replay":
        if not args.cassette:
            raise ProviderError("the replay provider needs --cassette")
        return ReplayProvider.from_file(args.cassette)
    if kind == "anthropic":
        from .providers.anthropic import AnthropicProvider

        return AnthropicProvider(model=args.model or suite.model)
    raise ProviderError(f"unknown provider {kind!r}; expected mock, replay or anthropic")


def _deterministic_only(args) -> bool:
    """Whether the caller explicitly asked to skip rubric grading."""
    return bool(getattr(args, "deterministic_only", False) or getattr(args, "no_judge", False))


def _build_judge(args, suite: Suite, main: Provider) -> Judge | None:
    if _deterministic_only(args):
        return None
    if not any(c.needs_judge for c in suite.cases):
        return None
    kind = (getattr(args, "judge_provider", "") or args.provider or suite.provider or "mock").lower()

    # A suite that asks for rubrics and a run that cannot grade them is a
    # configuration error, and it exits 2. It used to warn on stderr and carry
    # on, which CI swallowed, and every rubric-backed case then scored as a
    # pass. Silently grading less than the suite asks for is the one thing this
    # tool must never do.
    reuse_main = False
    if kind == "mock":
        script = _resolve_script(args, suite, "judge_script", "judge.mock.yaml")
        if not script:
            n = sum(1 for c in suite.cases if c.needs_judge)
            raise ProviderError(
                f"{n} case(s) in this suite carry a rubric, but no judge script was found. "
                f"Pass --judge-script, put judge.mock.yaml beside the suite, or run with "
                f"--deterministic-only to skip rubric grading on purpose (those cases will be "
                f"reported as NOT GRADED, and the gate will refuse the run unless you also "
                f"pass --allow-ungraded)."
            )
        try:
            provider: Provider = MockProvider.from_file(script, model=suite.judge.model)
        except MockScriptError as exc:
            n = sum(1 for c in suite.cases if c.needs_judge)
            raise ProviderError(
                f"{n} case(s) in this suite carry a rubric, and the judge script could not be "
                f"loaded: {exc}. Fix it, or run with --deterministic-only to skip rubric grading "
                f"on purpose."
            ) from exc
    elif kind == "anthropic":
        from .providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(model=suite.judge.model)
    else:
        provider, reuse_main = main, True

    # Judge calls were the one model call the cache never covered, so every
    # re-run re-billed every vote -- the costliest calls in a live run, and the
    # reason "a warm re-run makes no model calls" was not true.
    if not reuse_main:
        provider = _wrap_cache(provider, args)
    return Judge(provider, suite.judge)


def _wrap_cache(provider: Provider, args) -> Provider:
    mode = getattr(args, "cache", "rw")
    if mode == "off":
        return provider
    cache = ResponseCache(args.cache_path or cache_path(args.root))
    return CachingProvider(provider, cache, mode=mode)


def _select(suite: Suite, args):
    only = [c for c in (args.only or "").split(",") if c.strip()]
    tags = [t for t in (args.tags or "").split(",") if t.strip()]
    cases = suite.select(only=[o.strip() for o in only], tags=[t.strip() for t in tags])
    if not cases:
        raise SuiteError("no cases matched --only/--tags")
    return cases


def _do_run(args, suite: Suite):
    agent = load_agent(suite.target, search_paths=[args.root, str(Path(suite.path).parent), "."])
    base = _build_provider(args, suite)
    provider = _wrap_cache(base, args)
    judge = _build_judge(args, suite, provider)
    config = RunConfig(
        samples=args.samples,
        concurrency=args.concurrency,
        max_turns=args.max_turns,
        budget_tokens=args.budget,
        judge_enabled=not _deterministic_only(args),
        deterministic_only=_deterministic_only(args),
    )
    cases = _select(suite, args)
    runner = Runner(suite, agent, provider, judge=judge, config=config)
    try:
        return runner.run(cases)
    finally:
        provider.close()
        if judge is not None and judge.provider is not provider:
            judge.provider.close()


# --- commands ---------------------------------------------------------------


def cmd_run(args) -> int:
    suite = load_suite(args.suite)
    run = _do_run(args, suite)

    if args.json:
        console.print_json(run.to_json(include_traces=args.include_traces))
    else:
        render_run(run, console, verbose=args.verbose)
    if args.markdown:
        Path(args.markdown).write_text(markdown_summary(run), encoding="utf-8")
    if not args.no_save:
        path = save_run(run, args.root, redactor=Redactor() if args.redact_runs else None)
        if not args.json:
            note = " (redacted)" if args.redact_runs else " (contains full traces)"
            console.print(f"[dim]run saved to {path}{note}[/dim]")
    bad = [c for c in run.cases if c.status in (FAIL, ERROR, FLAKY)]
    if run.budget_exceeded:
        # A run that stopped early did not examine every case, so exit 0 would
        # be a claim it has no basis for. `gate` already refused these; `run`
        # reported them as success, which is the number CI reads.
        err_console.print(
            f"[yellow]the token budget was reached before every case ran[/yellow]: "
            f"{len(run.skipped)} case(s) were not examined, so this run cannot report success. "
            f"Raise --budget, or narrow the suite with --only/--tags."
        )
    return FAILED if (bad or run.ungraded_rubrics or run.budget_exceeded) else OK


def cmd_gate(args) -> int:
    suite = load_suite(args.suite)
    baseline_path = args.baseline or default_baseline_path(suite.path)
    baseline = Baseline.load(baseline_path)
    run = _do_run(args, suite)
    report = compare(
        baseline,
        run,
        GateConfig(
            score_epsilon=args.score_epsilon,
            allow_new_failures=args.allow_new_failures,
            allow_degraded=args.allow_degraded,
            flake_tolerance=args.flake_tolerance,
            allow_ungraded=args.allow_ungraded,
        ),
    )

    if args.json:
        console.print_json(json.dumps({"run": run.to_dict(), "gate": report.to_dict()}))
    else:
        render_run(run, console, verbose=args.verbose)
        render_gate(report, console)
    if args.markdown:
        Path(args.markdown).write_text(markdown_summary(run, report), encoding="utf-8")
    if not args.no_save:
        save_run(run, args.root, redactor=Redactor() if args.redact_runs else None)
    return OK if report.ok else FAILED


def cmd_accept(args) -> int:
    suite = load_suite(args.suite)
    path = Path(args.baseline or default_baseline_path(suite.path))
    # A baseline describes the whole suite. Recording one from a filtered run
    # would silently drop every case that was not selected, and the next gate
    # would treat them all as new.
    if (args.only or args.tags) and not args.force:
        err_console.print(
            "[red]refusing to write a baseline from a filtered run[/red]: --only/--tags would "
            "drop every case that did not run. Record the whole suite, or pass --force."
        )
        return MISUSE
    run = _do_run(args, suite)
    render_run(run, console, verbose=False)

    if run.ungraded_rubrics and not args.allow_ungraded:
        err_console.print(
            f"[red]refusing to record a partially graded run as the baseline[/red]: "
            f"{run.ungraded_rubrics} rubric(s) were not graded, so those cases have no recorded "
            f"verdict to hold. Grade them, or pass --allow-ungraded."
        )
        return FAILED
    if run.budget_exceeded and not args.force:
        # The cases the budget cut off have no verdict, and a baseline records
        # `skipped` for them. That is the worst possible entry to freeze: the
        # gate treats a case the baseline never graded as one it cannot compare,
        # so writing this file would blind the gate to those cases from here on.
        err_console.print(
            f"[red]refusing to record a budget-truncated run as the baseline[/red]: the token "
            f"budget was reached and {len(run.skipped)} case(s) were never examined. They would "
            f"be frozen as 'skipped', which is not a line anything can hold. Raise --budget, or "
            f"pass --force to record a baseline with gaps on purpose."
        )
        return FAILED
    if run.degraded and not args.allow_degraded:
        err_console.print(
            f"[red]refusing to record a degraded run as the baseline[/red] "
            f"({run.degraded_reason}). Fix the judge, or pass --allow-degraded."
        )
        return FAILED
    bad = [c for c in run.cases if c.status in (FAIL, ERROR, FLAKY)]
    if bad and not args.force:
        err_console.print(
            f"[red]refusing to record a baseline with {len(bad)} non-passing case(s)[/red]: "
            f"{', '.join(c.case_id for c in bad[:5])}. A baseline is the line you intend to hold; "
            f"pass --force to freeze known-bad behaviour on purpose."
        )
        return FAILED

    Baseline.from_run(run).save(path)
    console.print(f"[green]baseline written[/green] {path}  (score {run.score:.3f}, {len(run.cases)} cases)")
    return OK


def cmd_validate(args) -> int:
    suite = load_suite(args.suite)
    judged = sum(1 for c in suite.cases if c.needs_judge)
    console.print(f"[green]ok[/green] {suite.path}")
    console.print(f"  suite       {suite.name}")
    console.print(f"  target      {suite.target}")
    console.print(f"  cases       {len(suite.cases)} ({judged} with a rubric)")
    console.print(f"  tags        {', '.join(sorted({t for c in suite.cases for t in c.tags})) or '(none)'}")
    console.print(f"  fingerprint {suite.fingerprint}")
    if args.check_target:
        try:
            agent = load_agent(suite.target, search_paths=[args.root, str(Path(suite.path).parent), "."])
            console.print(f"  agent       {type(agent).__name__} with {len(agent.tools)} tool(s)")
        except AgentLoadError as exc:
            err_console.print(f"[red]target does not load:[/red] {exc}")
            return FAILED
    return OK


def cmd_calibrate(args) -> int:
    suite = load_suite(args.suite)
    raw = yaml.safe_load(Path(args.gold).read_text(encoding="utf-8"))
    examples = raw.get("examples") if isinstance(raw, dict) else raw
    if not isinstance(examples, list) or not examples:
        err_console.print(f"[red]{args.gold}: expected a non-empty list of labelled examples[/red]")
        return MISUSE

    provider = _wrap_cache(_build_provider(args, suite), args)
    try:
        judge = _build_judge(args, suite, provider)
        if judge is None:
            err_console.print("[red]no judge provider is configured; nothing to calibrate[/red]")
            return MISUSE

        result = judge.calibrate(examples)
        if args.json:
            console.print_json(json.dumps(result))
        else:
            verdict = "[green]trustworthy[/green]" if result["trustworthy"] else "[red]NOT trustworthy[/red]"
            console.print(
                f"\njudge {suite.judge.model}: agreed with humans on "
                f"{result['agreed']}/{result['scored']} ({result['agreement']:.0%}), "
                f"threshold {result['threshold']:.0%} -- {verdict}"
            )
            for d in result["disagreements"]:
                console.print(f"  [yellow]·[/yellow] #{d['index']} human said {d['human']}, judge said {d['judge']}")
                console.print(f"      response: {d['response']}")
        return OK if result["trustworthy"] else FAILED
    finally:
        provider.close()


def cmd_record(args) -> int:
    suite = load_suite(args.suite)
    args.provider = "anthropic"
    from .providers.anthropic import AnthropicProvider

    live = AnthropicProvider(model=args.model or suite.model)
    redactor = Redactor()
    provider = RecordingProvider(live, args.cassette, redact=lambda obj: redactor.scrub(obj)[0])
    try:
        agent = load_agent(suite.target, search_paths=[args.root, str(Path(suite.path).parent), "."])
        judge = _build_judge(args, suite, provider) if not args.no_judge else None
        runner = Runner(
            suite,
            agent,
            provider,
            judge=judge,
            config=RunConfig(samples=args.samples, concurrency=1, max_turns=args.max_turns),
        )
        run = runner.run(_select(suite, args))
    finally:
        provider.close()
    render_run(run, console, verbose=args.verbose)
    console.print(f"[green]cassette written[/green] {args.cassette} (redacted on the way in)")
    return OK


def cmd_promote(args) -> int:
    """Turn observed traces into suite cases, so fixtures come from reality."""
    data = load_run_dict(args.run)
    redactor = Redactor()
    cases: list[dict] = []
    for case in data.get("cases", []):
        samples = case.get("samples") or []
        trace = next((s.get("trace") for s in samples if s.get("trace")), None)
        if not trace:
            continue
        calls = [c for turn in trace.get("turns", []) for c in turn.get("tool_calls") or []]
        prompt = trace.get("prompt") or ""
        cases.append(
            {
                "id": case.get("case_id", "captured"),
                "prompt": prompt or "TODO: the prompt this trace came from",
                "note": "promoted from a recorded trace; review before committing",
                "expect": {
                    "policy": {"terminal": trace.get("terminal") or None},
                    "trajectory": {
                        "order": "subsequence",
                        "calls": [{"tool": c["name"], "args": c.get("args") or {}} for c in calls],
                    },
                },
            }
        )
    if not cases:
        err_console.print(f"[red]{args.run} holds no traces to promote[/red] (run with --include-traces)")
        return MISUSE

    skeleton = {"name": f"{data.get('suite_name', 'captured')}-captured", "target": data.get("target", ""), "cases": cases}
    text = yaml.safe_dump(redactor.scrub(skeleton)[0], sort_keys=False, width=100, allow_unicode=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        console.print(f"[green]wrote[/green] {args.out} with {len(cases)} case(s) -- review the assertions before committing")
    else:
        console.print(text)
    return OK


def cmd_cache(args) -> int:
    cache = ResponseCache(args.cache_path or cache_path(args.root))
    if args.action == "clear":
        console.print(f"cleared {cache.clear()} cached response(s)")
    else:
        stats = cache.stats()
        console.print(f"{stats['entries']} cached response(s) at {stats['path']}")
    cache.close()
    return OK


# --- argument parsing --------------------------------------------------------


def _add_run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("suite", help="path to the suite YAML")
    p.add_argument("--provider", default="", choices=["", "mock", "replay", "anthropic"],
                   help="where model calls go (default: the suite's 'provider', else mock)")
    p.add_argument("--script", default="", help="mock script (default: mock.yaml beside the suite)")
    p.add_argument("--judge-provider", default="", choices=["", "mock", "replay", "anthropic"])
    p.add_argument("--judge-script", default="", help="judge mock script (default: judge.mock.yaml beside the suite)")
    p.add_argument("--cassette", default="", help="cassette for --provider replay")
    p.add_argument("--model", default="", help="override the suite's model")
    p.add_argument("--samples", type=int, default=None, help="runs per case; >1 exposes flakiness")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--budget", type=int, default=None, metavar="TOKENS", help="stop the run once this many tokens are spent")
    p.add_argument(
        "--deterministic-only",
        action="store_true",
        help="skip every tier-2 rubric on purpose; affected cases report NOT GRADED, never pass",
    )
    p.add_argument("--no-judge", action="store_true", help=argparse.SUPPRESS)  # kept as an alias
    p.add_argument("--cache", default="rw", choices=["rw", "read", "refresh", "off"])
    p.add_argument("--cache-path", default="")
    p.add_argument("--only", default="", help="comma-separated case ids")
    p.add_argument("--tags", default="", help="comma-separated tags")
    p.add_argument("--root", default=".", help="project root for .tracebench and imports")
    p.add_argument("--json", action="store_true")
    p.add_argument("--markdown", default="", metavar="PATH", help="also write a markdown summary")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--include-traces", action="store_true", help="put full traces in --json output")
    p.add_argument(
        "--redact-runs",
        action="store_true",
        help="scrub saved run files before writing them; use when a run leaves this machine",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tracebench",
        description="A regression harness for tool-calling agents. Grades trajectories, not prose.",
    )
    p.add_argument("--version", action="version", version=f"tracebench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite and report")
    _add_run_flags(run)
    run.set_defaults(func=cmd_run)

    gate = sub.add_parser("gate", help="run a suite and compare it with the committed baseline")
    _add_run_flags(gate)
    gate.add_argument("--baseline", default="")
    gate.add_argument("--score-epsilon", type=float, default=0.0)
    gate.add_argument("--flake-tolerance", type=float, default=0.0)
    gate.add_argument("--allow-new-failures", action="store_true")
    gate.add_argument("--allow-degraded", action="store_true")
    gate.add_argument("--allow-ungraded", action="store_true",
                      help="accept a run that skipped rubrics the suite asks for")
    gate.set_defaults(func=cmd_gate)

    accept = sub.add_parser("accept", help="record the current behaviour as the baseline")
    _add_run_flags(accept)
    accept.add_argument("--baseline", default="")
    accept.add_argument("--allow-degraded", action="store_true")
    accept.add_argument("--allow-ungraded", action="store_true")
    accept.add_argument("--force", action="store_true", help="accept a baseline that is not all green")
    accept.set_defaults(func=cmd_accept)

    val = sub.add_parser("validate", help="parse a suite and show what it asserts")
    val.add_argument("suite")
    val.add_argument("--root", default=".")
    val.add_argument("--check-target", action="store_true", help="also import the agent")
    val.set_defaults(func=cmd_validate)

    cal = sub.add_parser("calibrate", help="measure judge agreement against human labels")
    _add_run_flags(cal)
    cal.add_argument("--gold", required=True, help="YAML file of labelled examples")
    cal.set_defaults(func=cmd_calibrate)

    rec = sub.add_parser("record", help="run against the live API and write a cassette")
    _add_run_flags(rec)
    rec.set_defaults(func=cmd_record)

    pro = sub.add_parser("promote", help="turn recorded traces into suite cases")
    pro.add_argument("run", help="a saved run JSON (.tracebench/runs/...)")
    pro.add_argument("--out", default="")
    pro.set_defaults(func=cmd_promote)

    ca = sub.add_parser("cache", help="inspect or clear the response cache")
    ca.add_argument("action", choices=["stats", "clear"], nargs="?", default="stats")
    ca.add_argument("--cache-path", default="")
    ca.add_argument("--root", default=".")
    ca.set_defaults(func=cmd_cache)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SuiteError, MockScriptError, CassetteError, BaselineError) as exc:
        err_console.print(f"[red]error[/red] {exc}")
        return MISUSE
    except AgentLoadError as exc:
        err_console.print(f"[red]could not load the agent under test[/red]\n{exc}")
        return MISUSE
    except ProviderError as exc:
        err_console.print(f"[red]provider error[/red] {exc}")
        return MISUSE
    except FileNotFoundError as exc:
        err_console.print(f"[red]error[/red] {exc}")
        return MISUSE
    except KeyboardInterrupt:
        err_console.print("\n[yellow]interrupted[/yellow]")
        return MISUSE


if __name__ == "__main__":
    sys.exit(main())
