"""Rendering a run for a human, and for a pull request.

The guiding rule: a failure must be readable without opening a JSON file.
Whoever sees this output is usually mid-task and mildly annoyed, so every
failure line names the case, the tier, and what actually happened, in that
order.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .gate import GateReport
from .models import ERROR, FAIL, FLAKY, PASS, SKIPPED, CaseVerdict, RunResult

_STYLE = {
    PASS: "green",
    FAIL: "red",
    ERROR: "red",
    FLAKY: "yellow",
    SKIPPED: "dim",
}
_GLYPH = {PASS: "PASS", FAIL: "FAIL", ERROR: "ERR ", FLAKY: "FLAK", SKIPPED: "SKIP"}
_TIER_NAME = {0: "policy", 1: "trajectory", 2: "rubric"}


def _status_text(status: str) -> Text:
    return Text(_GLYPH.get(status, status.upper()[:4]), style=_STYLE.get(status, "white"))


def render_run(run: RunResult, console: Console | None = None, verbose: bool = False) -> None:
    c = console or Console()

    table = Table(box=None, pad_edge=False, show_header=True, header_style="bold dim")
    table.add_column(" ", width=4)
    table.add_column("case", overflow="fold")
    table.add_column("samples", justify="right", width=8)
    table.add_column("detail", overflow="fold")

    for case in run.cases:
        detail = ""
        if case.status in (FAIL, ERROR, FLAKY):
            failure = case.first_failure
            if failure is not None:
                detail = f"[{_TIER_NAME.get(failure.tier, failure.tier)}] {failure.label}: {failure.detail}"
        elif case.status == SKIPPED:
            notes = [ch.detail for s in case.samples for ch in s.checks if ch.detail and ch.kind in ("rubric", "run")]
            detail = notes[0] if notes else "not graded"
        rate = f"{int(case.pass_rate * len(case.samples))}/{len(case.samples)}" if case.samples else "-"
        table.add_row(_status_text(case.status), case.case_id, rate, detail)

    c.print()
    c.print(table)

    if verbose:
        for case in run.cases:
            if case.status == PASS:
                continue
            for sample in case.samples:
                failed = [ch for ch in sample.checks if not ch.ok]
                if not failed:
                    continue
                c.print(f"\n[bold]{case.case_id}[/bold] (sample {sample.sample})")
                for ch in failed:
                    c.print(f"  [red]x[/red] [{_TIER_NAME.get(ch.tier, ch.tier)}] {ch.label}")
                    if ch.detail:
                        c.print(f"      {ch.detail}")
                if sample.trace is not None:
                    called = ", ".join(sample.trace.tool_names) or "(no tools)"
                    c.print(f"      [dim]tools: {called}[/dim]")
                    if sample.trace.final_text:
                        c.print(f"      [dim]said: {sample.trace.final_text[:200]}[/dim]")

    counts = {
        "passed": len(run.passed),
        "failed": len(run.failed),
        "flaky": len(run.flaky),
        "errored": len(run.errored),
        "skipped": len(run.skipped),
    }
    parts = [f"[green]{counts['passed']} passed[/green]"]
    if counts["failed"]:
        parts.append(f"[red]{counts['failed']} failed[/red]")
    if counts["errored"]:
        parts.append(f"[red]{counts['errored']} errored[/red]")
    if counts["flaky"]:
        parts.append(f"[yellow]{counts['flaky']} flaky[/yellow]")
    if counts["skipped"]:
        parts.append(f"[dim]{counts['skipped']} not graded[/dim]")

    graded = len(run.cases) - len(run.skipped)
    # "score 1.000" on a run that graded 4 of 7 cases is true and misleading.
    # The denominator belongs next to the number.
    scope = "" if graded == len(run.cases) else f" [dim](over {graded} of {len(run.cases)} graded)[/dim]"
    summary = (
        f"score [bold]{run.score:.3f}[/bold]{scope}   "
        + "  ".join(parts)
        + f"\n{run.samples} sample(s) per case  ·  {run.duration_s:.1f}s  ·  "
        f"{run.usage.requests} model call(s), {run.usage.cache_hits} from cache  ·  "
        f"{run.usage.input_tokens + run.usage.output_tokens} tokens"
    )
    if run.ungraded_rubrics:
        mode = "deterministic-only run" if run.deterministic_only else "no judge available"
        summary += (
            f"\n[yellow]{run.ungraded_rubrics} rubric(s) NOT GRADED ({mode}) -- "
            f"those cases are not graded, not passed[/yellow]"
        )
    if run.degraded:
        summary += f"\n[yellow]degraded: {run.degraded_reason}[/yellow]"
    if run.budget_exceeded:
        summary += "\n[yellow]stopped early: token budget reached[/yellow]"
    c.print(Panel(summary, title=f"{run.suite_name} · {run.provider}", title_align="left", border_style="dim"))


def render_gate(report: GateReport, console: Console | None = None) -> None:
    c = console or Console()
    c.print()
    for w in report.warnings:
        c.print(f"[yellow]warning[/yellow] {w}")

    if report.regressions or report.flakier:
        c.print("\n[bold red]Regressions[/bold red]")
        for d in report.regressions + report.flakier:
            note = f"  ({d.note})" if d.note else ""
            c.print(f"  [red]-[/red] {d.case_id}: {d.before} -> {d.after}{note}")
    if report.improvements:
        c.print("\n[bold green]Improvements[/bold green]")
        for d in report.improvements:
            c.print(f"  [green]+[/green] {d.case_id}: {d.before} -> {d.after}")
    if report.new_cases:
        c.print("\n[bold]New cases[/bold]")
        for d in report.new_cases:
            c.print(f"  [cyan]?[/cyan] {d.case_id}: {d.after}")
    if report.not_graded:
        c.print("\n[dim]Not graded in one of the two runs[/dim]")
        for d in report.not_graded:
            c.print(f"  [dim]·[/dim] {d.case_id}: {d.before} -> {d.after}")

    delta = report.score_delta
    arrow = "+" if delta >= 0 else ""
    verdict = "[bold green]GATE PASSED[/bold green]" if report.ok else "[bold red]GATE FAILED[/bold red]"
    body = f"{verdict}\nscore {report.score_before:.3f} -> {report.score_after:.3f} ({arrow}{delta:.3f})"
    if report.reasons:
        body += "\n\n" + "\n".join(f"· {r}" for r in report.reasons)
    c.print(Panel(body, border_style="green" if report.ok else "red"))


def markdown_summary(run: RunResult, gate: GateReport | None = None) -> str:
    """A compact report for a CI job summary or a PR comment."""
    lines = [f"### tracebench · {run.suite_name}", ""]
    if gate is not None:
        # Only a gate can report a gate. Saying "Gate passed" for a bare run
        # produced "**Gate passed** - score 0.000, 0/1 cases passing", which is
        # the exact false green this tool exists to prevent.
        headline = "**Gate passed**" if gate.ok else "**Gate failed**"
    else:
        bad = len(run.failed) + len(run.errored) + len(run.flaky)
        headline = "**No gate run** — " + ("all cases passing" if not bad else f"{bad} case(s) not passing")
    graded = len(run.cases) - len(run.skipped)
    scope = "" if graded == len(run.cases) else f" (over {graded} of {len(run.cases)} graded)"
    lines.append(
        f"{headline} — score `{run.score:.3f}`{scope}, {len(run.passed)}/{len(run.cases)} cases passing"
    )
    if run.ungraded_rubrics:
        mode = "deterministic-only run" if run.deterministic_only else "no judge available"
        lines.append(f"> {run.ungraded_rubrics} rubric(s) were NOT graded ({mode}); those cases are not graded, not passed.")
    if run.degraded:
        lines.append(f"> Degraded run: {run.degraded_reason}")
    lines.append("")

    if gate is not None and (gate.regressions or gate.flakier):
        lines += ["#### Regressions", "", "| case | before | after |", "| --- | --- | --- |"]
        for d in gate.regressions + gate.flakier:
            lines.append(f"| `{d.case_id}` | {d.before} | {d.after} |")
        lines.append("")

    bad = [c for c in run.cases if c.status in (FAIL, ERROR, FLAKY)]
    if bad:
        lines += ["#### Failing cases", "", "| case | status | first failure |", "| --- | --- | --- |"]
        for case in bad:
            f = case.first_failure
            detail = f"[{_TIER_NAME.get(f.tier, f.tier)}] {f.label}: {f.detail}" if f else ""
            detail = detail.replace("|", "\\|")[:180]
            lines.append(f"| `{case.case_id}` | {case.status} | {detail} |")
        lines.append("")

    lines.append(
        f"<sub>{run.samples} sample(s) per case · {run.usage.requests} model calls · "
        f"{run.usage.cache_hits} cache hits · {run.duration_s:.1f}s</sub>"
    )
    return "\n".join(lines)
