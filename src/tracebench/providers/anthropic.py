"""Adapter for the real Anthropic Messages API.

Kept deliberately small and imported lazily, so that the harness installs and
its whole test suite runs with no SDK and no API key. Everything
tracebench-specific lives on the other side of :class:`Provider`; this file is
only format translation plus a retry policy.
"""

from __future__ import annotations

import os
import random
import time

from ..models import ToolCall, Usage
from .base import CompletionRequest, CompletionResponse, Provider, ProviderError

# Transient conditions worth retrying. Anything else fails fast -- a 400 for a
# malformed tool schema will not fix itself on the third attempt.
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class AnthropicProvider(Provider):
    name = "live"

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        api_key: str | None = None,
        max_retries: int = 4,
        timeout: float = 120.0,
    ):
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ProviderError(
                "the anthropic provider needs the SDK: pip install 'tracebench[anthropic]'"
            ) from exc
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set. Run with --provider mock to use a scripted "
                "model, or --provider replay to use a recorded cassette."
            )
        self.model = model
        self.max_retries = max_retries
        self._client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=0)
        self._anthropic = anthropic

    @property
    def fingerprint(self) -> str:
        return self.model

    # --- format translation --------------------------------------------

    @staticmethod
    def _to_blocks(messages: list[dict]) -> list[dict]:
        """Neutral messages -> Anthropic content blocks."""
        out: list[dict] = []
        for m in messages:
            role = m.get("role")
            if role == "tool":
                content = [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.get("call_id") if isinstance(r, dict) else r.call_id,
                        "content": _as_text(r.get("content") if isinstance(r, dict) else r.content),
                        "is_error": bool(r.get("is_error") if isinstance(r, dict) else r.is_error),
                    }
                    for r in (m.get("tool_results") or [])
                ]
                if content:
                    out.append({"role": "user", "content": content})
                continue

            blocks: list[dict] = []
            if m.get("text"):
                blocks.append({"type": "text", "text": str(m["text"])})
            for c in m.get("tool_calls") or []:
                cd = c if isinstance(c, dict) else c.to_dict()
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": cd.get("id") or "call_0",
                        "name": cd["name"],
                        "input": cd.get("args") or {},
                    }
                )
            if blocks:
                out.append({"role": "assistant" if role == "assistant" else "user", "content": blocks})
        return out

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        kwargs = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": self._to_blocks(request.messages),
        }
        if request.system:
            kwargs["system"] = request.system
        if request.tools:
            kwargs["tools"] = request.tools

        msg = self._with_retries(kwargs)

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in msg.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                calls.append(ToolCall(name=block.name, args=dict(block.input or {}), id=block.id))

        usage = Usage(
            input_tokens=getattr(msg.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(msg.usage, "output_tokens", 0) or 0,
            requests=1,
        )
        return CompletionResponse(
            text="".join(text_parts).strip(),
            tool_calls=calls,
            stop_reason=getattr(msg, "stop_reason", "") or "end_turn",
            usage=usage,
            meta={"model": getattr(msg, "model", kwargs["model"]), "id": getattr(msg, "id", "")},
        )

    def _with_retries(self, kwargs: dict):
        """Exponential backoff with jitter on transient failures only."""
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._client.messages.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - SDK raises a family of types
                last = exc
                status = getattr(exc, "status_code", None)
                transient = status in _RETRY_STATUS or isinstance(
                    exc, getattr(self._anthropic, "APIConnectionError", ())
                )
                if not transient or attempt == self.max_retries - 1:
                    raise ProviderError(
                        f"anthropic call failed ({type(exc).__name__}): {exc}",
                        retryable=bool(transient),
                    ) from exc
                # Full jitter: cheaper on a rate limit than a thundering herd.
                time.sleep(random.uniform(0, min(2**attempt, 8)))
        raise ProviderError(f"anthropic call failed after {self.max_retries} attempts: {last}")


def _as_text(content) -> str:
    import json

    if isinstance(content, str):
        return content
    return json.dumps(content, default=str)
