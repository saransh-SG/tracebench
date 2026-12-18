"""The model-provider seam.

Every model call in the system goes through :class:`Provider`. That single
narrow interface is what makes the harness useful: the agent under test is
written once, and the harness decides whether its model calls are served by a
scripted mock, a recorded cassette, a cache, or the live API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..models import ToolCall, Usage


class ProviderError(RuntimeError):
    """A model call failed. Carries whether retrying could plausibly help."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class CompletionRequest:
    """One model call, in a provider-neutral shape.

    ``messages`` entries are mappings with ``role`` and any of ``text``,
    ``tool_calls`` and ``tool_results``. Keeping this neutral rather than
    adopting one vendor's block format means a second provider is an adapter,
    not a rewrite.
    """

    model: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    system: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    temperature: float = 0.0
    max_tokens: int = 1024
    # Distinguishes repeated samples of the same case so they do not collapse
    # onto one cache entry -- without this, k-sampling would be a no-op.
    sample_tag: str = "0"

    def cache_key_payload(self) -> dict:
        return {
            "model": self.model,
            "system": self.system,
            "messages": self.messages,
            "tools": self.tools,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "sample_tag": self.sample_tag,
        }

    def canonical(self) -> str:
        return json.dumps(self.cache_key_payload(), sort_keys=True, default=str)


@dataclass
class CompletionResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Usage = field(default_factory=Usage)
    meta: dict[str, Any] = field(default_factory=dict)
    from_cache: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "stop_reason": self.stop_reason,
            "usage": self.usage.to_dict(),
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: dict) -> "CompletionResponse":
        return CompletionResponse(
            text=d.get("text", ""),
            tool_calls=[ToolCall.from_dict(c) for c in d.get("tool_calls") or []],
            stop_reason=d.get("stop_reason", "end_turn"),
            usage=Usage.from_dict(d.get("usage")),
            meta=d.get("meta") or {},
        )


class Provider:
    """Base class. Subclasses implement :meth:`complete`."""

    name: str = "provider"

    @property
    def fingerprint(self) -> str:
        """Identity of *this* provider's behaviour, for cache keying.

        The request alone is not enough. Two providers can receive byte-identical
        requests and answer differently -- a mock whose script was edited is the
        obvious case, and it is not hypothetical: an early version of this cache
        happily served baseline answers to a deliberately regressed script, which
        made the gate report green. Whatever decides how a provider answers
        belongs in here.
        """
        return ""

    def complete(self, request: CompletionRequest) -> CompletionResponse:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        """Release any resources. Safe to call more than once."""
        return None

    def __enter__(self) -> "Provider":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def estimate_usage(request: CompletionRequest, text: str, calls: list[ToolCall]) -> Usage:
    """A rough token estimate, used by providers that do not report real ones.

    Four characters per token is crude, but the budget guard only needs an
    order of magnitude to stop a runaway run, and a fake precise number would
    be worse than an openly approximate one.
    """
    inp = len(request.canonical()) // 4
    out = (len(text) + sum(len(json.dumps(c.args, default=str)) for c in calls)) // 4
    return Usage(input_tokens=inp, output_tokens=out, requests=1)


def request_fingerprint(request: CompletionRequest, provider_name: str = "") -> str:
    """Content address for a model call.

    The tool schemas are part of the key on purpose. Editing a tool
    description changes model behaviour, so a cache keyed only on the prompt
    would serve a stale answer and quietly hide the very regression the
    harness exists to catch.
    """
    import hashlib

    blob = (provider_name + "|" + request.canonical()).encode()
    return hashlib.sha256(blob).hexdigest()
