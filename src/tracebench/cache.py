"""A content-addressed response cache.

Two jobs, and the second matters more than the first.

1. Cost. Re-running a suite after editing one assertion should not re-bill
   every model call.
2. Reproducibility. With a warm cache a run is deterministic, so a failure
   can be examined at leisure instead of chased.

The cache is keyed on the full request -- model, system prompt, messages,
tool schemas, temperature and sample index. Anything that can change the
model's behaviour is in the key, so a stale hit cannot mask a regression.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .providers.base import (
    CompletionRequest,
    CompletionResponse,
    Provider,
    request_fingerprint,
)

MODES = ("rw", "read", "refresh", "off")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key        TEXT PRIMARY KEY,
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,
    response   TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS responses_model ON responses(model);
"""


class ResponseCache:
    """SQLite-backed store. Safe to share across the runner's worker threads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # check_same_thread=False plus an explicit lock: the runner fans out
        # across threads, and sqlite's own thread check would reject them.
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def get(self, key: str) -> CompletionResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        try:
            return CompletionResponse.from_dict(json.loads(row[0]))
        except (json.JSONDecodeError, TypeError):
            # A corrupt row is not worth failing a run over; treat it as a miss.
            return None

    def put(self, key: str, provider: str, model: str, response: CompletionResponse) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, provider, model, response, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, provider, model, json.dumps(response.to_dict(), default=str), time.time()),
            )
            self._conn.commit()

    def stats(self) -> dict:
        with self._lock:
            n, oldest = self._conn.execute(
                "SELECT COUNT(*), MIN(created_at) FROM responses"
            ).fetchone()
        return {"entries": n or 0, "oldest": oldest, "path": str(self.path)}

    def clear(self) -> int:
        with self._lock:
            n = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
            self._conn.execute("DELETE FROM responses")
            self._conn.commit()
        return n or 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class CachingProvider(Provider):
    """Wraps another provider with :class:`ResponseCache`."""

    def __init__(self, inner: Provider, cache: ResponseCache, mode: str = "rw", owns_cache: bool = True):
        if mode not in MODES:
            raise ValueError(f"cache mode must be one of {list(MODES)}, got {mode!r}")
        self.inner = inner
        self.cache = cache
        self.mode = mode
        self.owns_cache = owns_cache
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return f"cached:{self.inner.name}"

    @property
    def _identity(self) -> str:
        """What answered, not merely what was asked."""
        return f"{self.inner.name}:{self.inner.fingerprint}"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if self.mode == "off":
            return self.inner.complete(request)

        key = request_fingerprint(request, self._identity)
        if self.mode in ("rw", "read"):
            hit = self.cache.get(key)
            if hit is not None:
                self.hits += 1
                hit.from_cache = True
                hit.usage.cache_hits = 1
                hit.usage.requests = 0
                return hit

        self.misses += 1
        resp = self.inner.complete(request)
        if self.mode in ("rw", "refresh"):
            self.cache.put(key, self.inner.name, request.model, resp)
        return resp

    def close(self) -> None:
        self.inner.close()
        if self.owns_cache:
            self.cache.close()
