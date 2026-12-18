"""Cassettes: record real traffic once, replay it for ever.

A cassette is JSON Lines -- one ``{"key", "request", "response"}`` object per
model call. Line-oriented because cassettes get committed, and a reviewer
should be able to read a diff of one.

Replay is what makes a suite built from production traces runnable in CI
without a key, and reproducible to the token.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .base import (
    CompletionRequest,
    CompletionResponse,
    Provider,
    ProviderError,
    request_fingerprint,
)


class CassetteError(ValueError):
    """A malformed or unusable cassette."""


class ReplayProvider(Provider):
    """Serves responses from a cassette. Never touches the network."""

    name = "replay"

    def __init__(self, entries: dict[str, dict], path: str = "", model: str = ""):
        self.entries = entries
        self.path = path
        self.model = model
        self.hits = 0
        self.misses = 0
        # The *answers* have to be in here, not only the questions. Keyed on
        # request keys alone, two cassettes recorded from the same prompts were
        # indistinguishable, so a shared cache served the first cassette's
        # replies for the second -- which is precisely how a cassette recorded
        # before a change would hide the change. See
        # tests/test_cache.py::test_two_cassettes_with_identical_request_keys.
        digest = hashlib.sha256()
        for key in sorted(entries):
            digest.update(key.encode())
            digest.update(b"\x00")
            digest.update(
                json.dumps(entries[key].get("response"), sort_keys=True, default=str).encode()
            )
            digest.update(b"\x1e")
        self._fingerprint = digest.hexdigest()[:16]

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @staticmethod
    def from_file(path: str | Path) -> "ReplayProvider":
        p = Path(path)
        if not p.is_file():
            raise CassetteError(f"cassette not found: {p}")
        entries: dict[str, dict] = {}
        model = ""
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CassetteError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            key = obj.get("key")
            if not key or "response" not in obj:
                raise CassetteError(f"{p}:{lineno}: each entry needs 'key' and 'response'")
            entries[key] = obj
            model = model or (obj.get("request") or {}).get("model", "")
        if not entries:
            raise CassetteError(f"{p}: cassette is empty")
        return ReplayProvider(entries, path=str(p), model=model)

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        key = request_fingerprint(request, "live")
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            raise ProviderError(
                f"cassette {Path(self.path).name or '<memory>'} has no recording for this call "
                f"(key {key[:12]}). The agent asked something it did not ask when the cassette "
                f"was recorded -- re-record with 'tracebench record', or run with --provider mock.",
                retryable=False,
            )
        self.hits += 1
        resp = CompletionResponse.from_dict(entry["response"])
        resp.from_cache = True
        return resp


class RecordingProvider(Provider):
    """Wraps a live provider and writes every call to a cassette."""

    name = "recording"

    def __init__(self, inner: Provider, path: str | Path, redact=None):
        self.inner = inner
        self.path = Path(path)
        self.redact = redact
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[str] = set()
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    try:
                        self._seen.add(json.loads(line)["key"])
                    except (json.JSONDecodeError, KeyError):
                        continue

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        resp = self.inner.complete(request)
        key = request_fingerprint(request, "live")
        if key not in self._seen:
            payload = {
                "key": key,
                "request": request.cache_key_payload(),
                "response": resp.to_dict(),
            }
            if self.redact is not None:
                payload = self.redact(payload)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
            self._seen.add(key)
        return resp

    def close(self) -> None:
        self.inner.close()
