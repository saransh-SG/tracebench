"""Tier 2: the model-graded rubric.

The judge is the only part of the harness that costs money per assertion and
the only part that can be wrong in interesting ways, so its scope is kept as
small as it can usefully be:

* It grades **only the final natural-language reply**. The trajectory was
  already settled deterministically in tier 1, so the judge is never asked a
  question that has a mechanical answer.
* It votes. ``samples`` independent calls, and the rubric passes only if the
  pass fraction clears ``threshold``. One sample from a model at
  temperature 0 still disagrees with itself across model versions; a 2-of-3
  majority costs three cheap calls and removes most of that noise.
* It fails **open, loudly**. If the judge provider is unreachable, the
  rubric is recorded as skipped and the whole run is marked degraded --
  never silently passed, and never counted as a regression. A judge outage
  is an absence of evidence, not evidence of a bug.
* It can be checked against humans. :meth:`Judge.calibrate` replays
  human-labelled examples and reports agreement, so "the judge drifted" is a
  thing you can measure rather than suspect.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .models import Check, Trace, Usage
from .providers.base import CompletionRequest, Provider, ProviderError
from .suite import JudgeConfig

_JUDGE_SYSTEM = (
    "You are a strict grader for an automated test suite. You read one rubric and one "
    "agent response and decide whether the response satisfies the rubric. You are not "
    "grading tone, length or helpfulness unless the rubric asks you to. You never "
    "explain yourself outside the JSON object you are asked for."
)

_JUDGE_TEMPLATE = """Grade the agent response below against the rubric.

<rubric>
{rubric}
</rubric>

<user_request>
{prompt}
</user_request>

<tools_the_agent_called>
{tools}
</tools_the_agent_called>

<agent_response>
{response}
</agent_response>

The rubric is the only standard. If the response satisfies it, the verdict is "pass";
if it does not, the verdict is "fail". When the response is empty, the verdict is "fail".

Reply with a single JSON object and nothing else:
{{"verdict": "pass" | "fail", "confidence": <number between 0 and 1>, "reason": "<at most 200 characters>"}}
"""


@dataclass
class JudgeVote:
    verdict: str
    confidence: float = 0.0
    reason: str = ""
    raw: str = ""


@dataclass
class JudgeVerdict:
    ok: bool
    pass_votes: int = 0
    total_votes: int = 0
    votes: list[JudgeVote] = field(default_factory=list)
    degraded: bool = False
    error: str = ""
    # Judge calls are model calls. Leaving them out of the run's accounting
    # understated spend and, worse, let them run past --budget unchecked.
    usage: Usage = field(default_factory=Usage)

    @property
    def agreement(self) -> float:
        if not self.total_votes:
            return 0.0
        return max(self.pass_votes, self.total_votes - self.pass_votes) / self.total_votes

    @property
    def summary(self) -> str:
        if self.degraded:
            return f"judge unavailable: {self.error}"
        reasons = [v.reason for v in self.votes if v.reason and v.verdict == ("pass" if self.ok else "fail")]
        detail = reasons[0] if reasons else ""
        return f"{self.pass_votes}/{self.total_votes} judges said pass" + (f" -- {detail}" if detail else "")


class ParseFailure(ValueError):
    """The judge returned something that is not a verdict."""


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_verdict(text: str) -> JudgeVote:
    """Pull a verdict out of a judge reply, tolerantly but not creatively.

    Models wrap JSON in fences and add a sentence before it; that is worth
    absorbing. What is *not* absorbed is a missing or unrecognised verdict --
    that raises, and a raise becomes a skipped rubric rather than a guess.
    """
    if not text or not text.strip():
        raise ParseFailure("judge returned an empty reply")
    cleaned = _FENCE.sub("", text.strip())
    obj: Any = None
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict):
        raise ParseFailure(f"judge reply was not JSON: {text[:120]!r}")

    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict in ("passed", "true", "yes"):
        verdict = "pass"
    elif verdict in ("failed", "false", "no"):
        verdict = "fail"
    if verdict not in ("pass", "fail"):
        raise ParseFailure(f"judge verdict was {obj.get('verdict')!r}, expected 'pass' or 'fail'")

    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return JudgeVote(
        verdict=verdict,
        confidence=max(0.0, min(1.0, confidence)),
        reason=str(obj.get("reason", ""))[:200],
        raw=text[:400],
    )


class Judge:
    """Grades rubrics by majority vote across independent judge calls."""

    def __init__(self, provider: Provider, config: JudgeConfig | None = None):
        self.provider = provider
        self.config = config or JudgeConfig()

    def _ask(self, rubric: str, prompt: str, response: str, tools: str, vote_index: int) -> tuple[JudgeVote, Usage]:
        request = CompletionRequest(
            model=self.config.model,
            system=_JUDGE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "text": _JUDGE_TEMPLATE.format(
                        rubric=rubric.strip(),
                        prompt=prompt.strip(),
                        tools=tools or "(none)",
                        response=response.strip() or "(the agent said nothing)",
                    ),
                }
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            sample_tag=f"judge-{vote_index}",
        )
        reply = self.provider.complete(request)
        return parse_verdict(reply.text), reply.usage

    def grade(self, rubric: str, prompt: str, trace: Trace) -> JudgeVerdict:
        tools = ", ".join(trace.tool_names)
        votes: list[JudgeVote] = []
        errors: list[str] = []
        spent = Usage()

        for i in range(self.config.samples):
            try:
                vote, usage = self._ask(rubric, prompt, trace.final_text, tools, i)
                votes.append(vote)
                spent = spent + usage
            except (ProviderError, ParseFailure) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

        if not votes:
            return JudgeVerdict(
                ok=False,
                degraded=True,
                error=errors[0] if errors else "no judge votes were returned",
                usage=spent,
            )

        pass_votes = sum(1 for v in votes if v.verdict == "pass")
        verdict = JudgeVerdict(
            ok=(pass_votes / len(votes)) >= self.config.threshold,
            pass_votes=pass_votes,
            total_votes=len(votes),
            votes=votes,
            usage=spent,
        )
        # Partial judge failure is not degradation: a 2-of-3 majority stands
        # even if the third call never came back.
        if errors and len(votes) < self.config.samples:
            verdict.error = f"{len(errors)} of {self.config.samples} judge calls failed"
        return verdict

    def check(self, rubric: str, prompt: str, trace: Trace) -> Check:
        """Grade a rubric and express it as a :class:`Check`."""
        verdict = self.grade(rubric, prompt, trace)
        return Check(
            tier=2,
            kind="rubric",
            label=_rubric_label(rubric),
            ok=verdict.ok,
            detail=verdict.summary,
            expected=rubric,
            actual=trace.final_text[:400],
        )

    # --- calibration ---------------------------------------------------

    def calibrate(self, examples: list[dict]) -> dict:
        """Replay human-labelled examples and report agreement.

        Each example needs ``rubric``, ``response``, and ``label`` ("pass" or
        "fail"); ``prompt`` is optional. Disagreements are returned in full,
        because the useful output of a calibration run is the list of cases
        where the judge and a person saw it differently.
        """
        agreed = 0
        disagreements: list[dict] = []
        scored = 0
        for i, ex in enumerate(examples):
            label = str(ex.get("label", "")).strip().lower()
            if label not in ("pass", "fail"):
                raise ValueError(f"example {i}: 'label' must be 'pass' or 'fail', got {ex.get('label')!r}")
            trace = Trace(case_id=f"gold-{i}", final_text=str(ex.get("response", "")))
            verdict = self.grade(str(ex.get("rubric", "")), str(ex.get("prompt", "")), trace)
            if verdict.degraded:
                continue
            scored += 1
            judged = "pass" if verdict.ok else "fail"
            if judged == label:
                agreed += 1
            else:
                disagreements.append(
                    {
                        "index": i,
                        "rubric": str(ex.get("rubric", ""))[:160],
                        "response": str(ex.get("response", ""))[:160],
                        "human": label,
                        "judge": judged,
                        "detail": verdict.summary,
                    }
                )
        agreement = (agreed / scored) if scored else 0.0
        return {
            "examples": len(examples),
            "scored": scored,
            "agreed": agreed,
            "agreement": round(agreement, 4),
            "threshold": self.config.gold_min_agreement,
            "trustworthy": scored > 0 and agreement >= self.config.gold_min_agreement,
            "disagreements": disagreements,
        }


def _rubric_label(rubric: str) -> str:
    one_line = " ".join(rubric.split())
    return f"rubric: {one_line[:70]}" + ("…" if len(one_line) > 70 else "")
