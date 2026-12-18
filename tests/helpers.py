"""Shared fixtures for the tests."""

from __future__ import annotations

from tracebench.agent import Agent
from tracebench.models import ToolCall, Trace, Turn
from tracebench.providers.base import CompletionRequest, CompletionResponse, Provider, ProviderError


def trace_with(
    calls: list[tuple[str, dict]] | None = None,
    *,
    text: str = "",
    terminal: str = "answered",
    case_id: str = "c",
    error: str | None = None,
    tool_errors: list[str] | None = None,
) -> Trace:
    """Build a Trace directly, for tests about assertions rather than agents."""
    from tracebench.models import ToolResult

    turns: list[Turn] = []
    tool_calls = [ToolCall(name=n, args=a, id=f"t{i}") for i, (n, a) in enumerate(calls or [])]
    if tool_calls:
        turns.append(Turn(role="assistant", tool_calls=tool_calls))
        turns.append(
            Turn(
                role="tool",
                tool_results=[
                    ToolResult(
                        call_id=c.id,
                        name=c.name,
                        content={"ok": True},
                        is_error=c.name in (tool_errors or []),
                    )
                    for c in tool_calls
                ],
            )
        )
    turns.append(Turn(role="assistant", text=text))
    return Trace(case_id=case_id, turns=turns, final_text=text, terminal=terminal, error=error)


class FixedAgent(Agent):
    """Returns a prepared trace. Optionally differs per sample, to model flakiness."""

    def __init__(self, traces: dict[int, Trace] | None = None, default: Trace | None = None):
        self.traces = traces or {}
        self.default = default or trace_with(text="ok")
        self.calls = 0

    def run(self, prompt, context, provider, sample: int = 0) -> Trace:
        self.calls += 1
        import copy

        return copy.deepcopy(self.traces.get(sample, self.default))


class ExplodingAgent(Agent):
    """Raises, to prove the runner reports rather than crashes."""

    def run(self, prompt, context, provider, sample: int = 0) -> Trace:
        raise RuntimeError("the agent is broken")


class CountingProvider(Provider):
    name = "counting"

    def __init__(self, text: str = "hello", calls: list[ToolCall] | None = None, fingerprint: str = "fp"):
        self.text = text
        self._calls = calls or []
        self.seen = 0
        self._fp = fingerprint

    @property
    def fingerprint(self) -> str:
        return self._fp

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.seen += 1
        return CompletionResponse(text=self.text, tool_calls=list(self._calls))


class DeadProvider(Provider):
    name = "dead"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise ProviderError("provider is down", retryable=True)


JUDGE_PASS = '{"verdict": "pass", "confidence": 0.9, "reason": "fine"}'
JUDGE_FAIL = '{"verdict": "fail", "confidence": 0.9, "reason": "not fine"}'
