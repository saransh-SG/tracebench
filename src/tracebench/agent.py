"""The contract between the harness and the system under test.

An agent is anything with tool schemas and a ``run`` method. That is the
whole interface. It is deliberately narrow so the harness tests *your* agent
loop -- your retry logic, your tool dispatch, your prompt assembly -- rather
than a reimplementation of it living inside the test framework. The only
thing the harness injects is the provider, which is what lets the same agent
run against a mock, a cassette or the live API unchanged.

:func:`tool_loop` is offered as a convenience for the common shape. Agents
with their own control flow should ignore it and build the ``Trace``
themselves.
"""

from __future__ import annotations

import importlib
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from .models import ToolCall, ToolResult, Trace, Turn, Usage
from .providers.base import CompletionRequest, Provider, ProviderError

# A tool dispatcher: (name, args) -> (content, is_error)
Dispatch = Callable[[str, dict], tuple[Any, bool]]


class Agent(ABC):
    """Base class for a system under test."""

    name: str = "agent"
    system: str = ""

    @property
    def tools(self) -> list[dict[str, Any]]:
        """JSON-schema tool definitions, in the provider's wire format."""
        return []

    @abstractmethod
    def run(self, prompt: str, context: dict[str, Any], provider: Provider, sample: int = 0) -> Trace:
        """Answer ``prompt`` and return the full trace of what happened."""


class AgentLoadError(ImportError):
    """The ``module:Class`` target could not be resolved."""


def load_agent(target: str, search_paths: list[str] | None = None) -> Agent:
    """Instantiate an agent from a ``module.path:ClassName`` string."""
    if ":" not in target:
        raise AgentLoadError(f"target {target!r} must look like 'module.path:ClassName'")
    module_name, _, attr = target.partition(":")

    added: list[str] = []
    for p in search_paths or []:
        resolved = str(Path(p).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
            added.append(resolved)
    try:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise AgentLoadError(
                f"could not import {module_name!r} for target {target!r}: {exc}. "
                f"Searched: {', '.join(sys.path[:4])}"
            ) from exc
        if not hasattr(module, attr):
            raise AgentLoadError(f"{module_name!r} has no attribute {attr!r}")
        obj = getattr(module, attr)
        instance = obj() if isinstance(obj, type) else obj
        if not hasattr(instance, "run"):
            raise AgentLoadError(f"{target!r} has no 'run' method; it does not satisfy the Agent contract")
        return instance
    finally:
        for p in added:
            # Leave sys.path as we found it; a long-lived process running
            # several suites should not accumulate import paths.
            try:
                sys.path.remove(p)
            except ValueError:
                pass


def tool_loop(
    provider: Provider,
    *,
    prompt: str,
    dispatch: Dispatch,
    model: str = "",
    system: str = "",
    tools: list[dict] | None = None,
    max_turns: int = 8,
    sample: int = 0,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    case_id: str = "",
) -> Trace:
    """Run a standard tool-calling loop and record every step.

    Two behaviours worth knowing about:

    * An unknown tool name is returned to the model as a tool *error*, not
      raised. Real models hallucinate tool names, and the interesting
      question is whether the agent recovers -- which it cannot demonstrate
      if the harness crashes first.
    * Hitting ``max_turns`` ends the trace with terminal ``"max_turns"``
      rather than an error, so a suite can assert on a runaway loop instead
      of merely seeing it blow up.
    """
    started = time.perf_counter()
    trace = Trace(case_id=case_id, sample=sample, prompt=prompt)
    messages: list[dict[str, Any]] = [{"role": "user", "text": prompt}]
    usage = Usage()

    for _ in range(max_turns):
        request = CompletionRequest(
            model=model,
            messages=list(messages),
            system=system,
            tools=tools or [],
            temperature=temperature,
            max_tokens=max_tokens,
            sample_tag=str(sample),
        )
        try:
            response = provider.complete(request)
        except ProviderError as exc:
            trace.error = str(exc)
            trace.terminal = "provider_error"
            trace.usage = usage
            trace.duration_ms = int((time.perf_counter() - started) * 1000)
            return trace

        usage = usage + response.usage
        trace.turns.append(
            Turn(role="assistant", text=response.text, tool_calls=list(response.tool_calls))
        )
        messages.append(
            {
                "role": "assistant",
                "text": response.text,
                "tool_calls": [c.to_dict() for c in response.tool_calls],
            }
        )

        if not response.tool_calls:
            trace.final_text = response.text
            trace.terminal = "answered"
            trace.usage = usage
            trace.duration_ms = int((time.perf_counter() - started) * 1000)
            return trace

        results: list[ToolResult] = []
        for call in response.tool_calls:
            try:
                content, is_error = dispatch(call.name, dict(call.args))
            except Exception as exc:  # noqa: BLE001 - a tool bug is data, not a crash
                content, is_error = f"{type(exc).__name__}: {exc}", True
            results.append(
                ToolResult(call_id=call.id, name=call.name, content=content, is_error=is_error)
            )
        trace.turns.append(Turn(role="tool", tool_results=results))
        messages.append({"role": "tool", "tool_results": [r.to_dict() for r in results]})

    trace.terminal = "max_turns"
    trace.final_text = trace.turns[-1].text if trace.turns else ""
    trace.usage = usage
    trace.duration_ms = int((time.perf_counter() - started) * 1000)
    return trace
