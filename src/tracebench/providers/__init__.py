"""Model providers and the factory that builds them from CLI flags."""

from __future__ import annotations

from .base import (
    CompletionRequest,
    CompletionResponse,
    Provider,
    ProviderError,
    estimate_usage,
)
from .mock import MockProvider
from .replay import ReplayProvider, RecordingProvider

__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "Provider",
    "ProviderError",
    "estimate_usage",
    "MockProvider",
    "ReplayProvider",
    "RecordingProvider",
    "build_provider",
]


def build_provider(kind: str, *, model: str = "", script: str = "", cassette: str = "", **kw):
    """Construct a provider by name. Keeps the CLI free of import gymnastics."""
    kind = (kind or "mock").lower()
    if kind == "mock":
        if not script:
            raise ProviderError("the mock provider needs --script pointing at a mock script")
        return MockProvider.from_file(script, model=model or "mock")
    if kind == "replay":
        if not cassette:
            raise ProviderError("the replay provider needs --cassette")
        return ReplayProvider.from_file(cassette)
    if kind == "anthropic":
        from .anthropic import AnthropicProvider  # imported lazily: optional dependency

        return AnthropicProvider(model=model or "claude-sonnet-5-5", **kw)
    raise ProviderError(f"unknown provider {kind!r}; expected mock, replay or anthropic")
