"""Core data model.

Everything that crosses a module boundary in tracebench is one of these types.
They are plain dataclasses with explicit ``to_dict`` so that a run can be
serialised to JSON, committed as a baseline, and diffed by a human in a code
review. That last property is why there is no pickling anywhere.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

JSON = Any

# --- what the agent did -----------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    name: str
    args: dict[str, JSON] = field(default_factory=dict)
    id: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "args": self.args, "id": self.id}

    @staticmethod
    def from_dict(d: dict) -> "ToolCall":
        return ToolCall(name=d["name"], args=d.get("args") or {}, id=d.get("id", ""))


@dataclass
class ToolResult:
    """What the harness-hosted tool returned for a call."""

    call_id: str
    name: str
    content: JSON = None
    is_error: bool = False

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "content": self.content,
            "is_error": self.is_error,
        }


@dataclass
class Turn:
    """One step of the agent loop.

    ``role`` is "assistant" when the model spoke or asked for tools, and
    "tool" when the harness fed results back in.
    """

    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "tool_results": [r.to_dict() for r in self.tool_results],
        }


@dataclass
class Usage:
    """Token and request accounting, summed across a run."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    cache_hits: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            requests=self.requests + other.requests,
            cache_hits=self.cache_hits + other.cache_hits,
        )

    def to_dict(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "requests": self.requests,
            "cache_hits": self.cache_hits,
        }

    @staticmethod
    def from_dict(d: dict) -> "Usage":
        d = d or {}
        return Usage(
            input_tokens=d.get("input_tokens", 0),
            output_tokens=d.get("output_tokens", 0),
            requests=d.get("requests", 0),
            cache_hits=d.get("cache_hits", 0),
        )


@dataclass
class Trace:
    """One complete execution of the agent under test for one case."""

    case_id: str
    sample: int = 0
    prompt: str = ""
    turns: list[Turn] = field(default_factory=list)
    final_text: str = ""
    terminal: str = ""
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    duration_ms: int = 0

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Every tool call, flattened, in the order the agent made them."""
        out: list[ToolCall] = []
        for turn in self.turns:
            out.extend(turn.tool_calls)
        return out

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def results_for(self, name: str) -> list[ToolResult]:
        out: list[ToolResult] = []
        for turn in self.turns:
            out.extend(r for r in turn.tool_results if r.name == name)
        return out

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "sample": self.sample,
            "prompt": self.prompt,
            "turns": [t.to_dict() for t in self.turns],
            "final_text": self.final_text,
            "terminal": self.terminal,
            "usage": self.usage.to_dict(),
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


# --- what the harness concluded ---------------------------------------------

PASS = "pass"
FAIL = "fail"
ERROR = "error"
SKIPPED = "skipped"
FLAKY = "flaky"


@dataclass
class Check:
    """One assertion result.

    ``tier`` is 0 for policy invariants, 1 for trajectory and argument
    matching, 2 for anything that needed a judge model. The tier is carried
    all the way to the report because a tier-0 failure and a tier-2 failure
    deserve very different reactions from whoever reads it.
    """

    tier: int
    kind: str
    label: str
    ok: bool
    detail: str = ""
    expected: JSON = None
    actual: JSON = None

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "kind": self.kind,
            "label": self.label,
            "ok": self.ok,
            "detail": self.detail,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass
class SampleVerdict:
    """The outcome of one sample (one replay) of one case."""

    case_id: str
    sample: int
    status: str
    checks: list[Check] = field(default_factory=list)
    trace: Trace | None = None
    judge_degraded: bool = False

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def to_dict(self, include_trace: bool = False) -> dict:
        d = {
            "case_id": self.case_id,
            "sample": self.sample,
            "status": self.status,
            "checks": [c.to_dict() for c in self.checks],
            "judge_degraded": self.judge_degraded,
        }
        if include_trace and self.trace is not None:
            d["trace"] = self.trace.to_dict()
        return d


@dataclass
class CaseVerdict:
    """The aggregate outcome of every sample of one case.

    ``status`` collapses the samples: all passing is ``pass``, none passing is
    ``fail``, and a mixture is ``flaky`` -- which is reported as its own state
    rather than rounded to the majority, because a case that passes two times
    in three is a different engineering problem from one that always passes.
    """

    case_id: str
    status: str
    pass_rate: float = 0.0
    weight: float = 1.0
    samples: list[SampleVerdict] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @property
    def first_failure(self) -> Check | None:
        for s in self.samples:
            for c in s.checks:
                if not c.ok:
                    return c
        return None

    @property
    def counted_pass(self) -> bool:
        """Whether this case counts towards the score. Flaky never does."""
        return self.status == PASS

    def to_dict(self, include_traces: bool = False) -> dict:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "pass_rate": round(self.pass_rate, 4),
            "weight": self.weight,
            "tags": self.tags,
            "samples": [s.to_dict(include_traces) for s in self.samples],
        }


@dataclass
class RunResult:
    """A whole suite execution. This is what gets written to disk."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    suite_name: str = ""
    suite_path: str = ""
    target: str = ""
    provider: str = ""
    model: str = ""
    samples: int = 1
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    cases: list[CaseVerdict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    degraded: bool = False
    degraded_reason: str = ""
    budget_exceeded: bool = False
    suite_fingerprint: str = ""
    # Rubrics the suite asked for and the run did not grade. Tracked separately
    # from `degraded` because the gate must be able to refuse a run on this
    # alone: a case whose rubric never ran has not passed, it was not checked.
    ungraded_rubrics: int = 0
    deterministic_only: bool = False

    # --- derived -------------------------------------------------------

    def by_status(self, status: str) -> list[CaseVerdict]:
        return [c for c in self.cases if c.status == status]

    @property
    def passed(self) -> list[CaseVerdict]:
        return self.by_status(PASS)

    @property
    def failed(self) -> list[CaseVerdict]:
        return self.by_status(FAIL)

    @property
    def flaky(self) -> list[CaseVerdict]:
        return self.by_status(FLAKY)

    @property
    def errored(self) -> list[CaseVerdict]:
        return self.by_status(ERROR)

    @property
    def skipped(self) -> list[CaseVerdict]:
        return self.by_status(SKIPPED)

    @property
    def score(self) -> float:
        """Weighted fraction of cases that passed every sample.

        Skipped cases are excluded from the denominator rather than counted as
        failures: a case skipped because the judge was unreachable is an
        absence of evidence, not evidence of a regression.
        """
        scored = [c for c in self.cases if c.status != SKIPPED]
        total = sum(c.weight for c in scored)
        if total == 0:
            return 0.0
        got = sum(c.weight for c in scored if c.counted_pass)
        return got / total

    @property
    def duration_s(self) -> float:
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    def to_dict(self, include_traces: bool = False) -> dict:
        return {
            "run_id": self.run_id,
            "suite_name": self.suite_name,
            "suite_path": self.suite_path,
            "suite_fingerprint": self.suite_fingerprint,
            "target": self.target,
            "provider": self.provider,
            "model": self.model,
            "samples": self.samples,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "score": round(self.score, 4),
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "budget_exceeded": self.budget_exceeded,
            "ungraded_rubrics": self.ungraded_rubrics,
            "deterministic_only": self.deterministic_only,
            "usage": self.usage.to_dict(),
            "cases": [c.to_dict(include_traces) for c in self.cases],
        }

    def to_json(self, include_traces: bool = False) -> str:
        return json.dumps(self.to_dict(include_traces), indent=2, sort_keys=True)
