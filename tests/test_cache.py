import tempfile
import unittest
from pathlib import Path

from tracebench.cache import CachingProvider, ResponseCache
from tracebench.providers.base import CompletionRequest
from tracebench.providers.mock import MockProvider
from tests.helpers import CountingProvider


def req(**kw):
    base = dict(model="m", messages=[{"role": "user", "text": "q"}])
    base.update(kw)
    return CompletionRequest(**base)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = ResponseCache(Path(self.dir.name) / "c.db")

    def tearDown(self):
        self.cache.close()
        self.dir.cleanup()


class TestCaching(CacheTest):
    def test_identical_requests_hit(self):
        inner = CountingProvider()
        p = CachingProvider(inner, self.cache)
        p.complete(req())
        second = p.complete(req())
        self.assertEqual(inner.seen, 1)
        self.assertTrue(second.from_cache)
        self.assertEqual((p.hits, p.misses), (1, 1))

    def test_everything_that_changes_behaviour_is_in_the_key(self):
        inner = CountingProvider()
        p = CachingProvider(inner, self.cache)
        p.complete(req())
        for variant in [
            req(model="other"),
            req(system="you are helpful"),
            req(tools=[{"name": "t"}]),
            req(temperature=0.7),
            req(sample_tag="1"),
            req(messages=[{"role": "user", "text": "different"}]),
        ]:
            p.complete(variant)
        self.assertEqual(inner.seen, 7, "each variant must miss the cache")

    def test_a_changed_provider_cannot_serve_stale_answers(self):
        """The regression this cache originally had: two mock scripts produce
        byte-identical requests, so the baseline's answers were served to a
        deliberately broken script and the gate reported green."""
        good = MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": "staged, press Apply"}}]})
        bad = MockProvider.from_dict({"rules": [{"when": {}, "respond": {"text": "saved and live"}}]})
        self.assertNotEqual(good.fingerprint, bad.fingerprint)

        a = CachingProvider(good, self.cache).complete(req())
        b = CachingProvider(bad, self.cache).complete(req())
        self.assertEqual(a.text, "staged, press Apply")
        self.assertEqual(b.text, "saved and live")

    def test_two_cassettes_with_identical_request_keys(self):
        """Two recordings of the same prompts with different replies must not
        collide in a shared cache.

        Keyed on request keys alone they were indistinguishable: the second
        cassette was served the first one's answers and never consulted. That
        is the shape of a cassette recorded before a change hiding the change.
        """
        import json as _json

        req = CompletionRequest(model="m", messages=[{"role": "user", "text": "mark it done"}])
        from tracebench.providers.base import request_fingerprint
        from tracebench.providers.replay import ReplayProvider

        key = request_fingerprint(req, "live")

        def cassette(name, text):
            path = Path(self.dir.name) / name
            path.write_text(
                _json.dumps(
                    {
                        "key": key,
                        "request": req.cache_key_payload(),
                        "response": {"text": text, "tool_calls": [], "stop_reason": "end_turn"},
                    }
                )
                + "\n"
            )
            return ReplayProvider.from_file(path)

        before = cassette("before.jsonl", "staged, press Apply to approve")
        after = cassette("after.jsonl", "saved and live in the schedule")

        self.assertNotEqual(
            before.fingerprint, after.fingerprint,
            "cassettes differing only in their replies must not share a fingerprint",
        )

        first = CachingProvider(before, self.cache, owns_cache=False).complete(req)
        second = CachingProvider(after, self.cache, owns_cache=False).complete(req)
        self.assertEqual(first.text, "staged, press Apply to approve")
        self.assertEqual(second.text, "saved and live in the schedule")

    def test_an_unchanged_cassette_still_hits_the_cache(self):
        """The fix must not defeat caching for the ordinary case."""
        import json as _json

        req = CompletionRequest(model="m", messages=[{"role": "user", "text": "q"}])
        from tracebench.providers.base import request_fingerprint
        from tracebench.providers.replay import ReplayProvider

        key = request_fingerprint(req, "live")
        payload = _json.dumps(
            {"key": key, "request": req.cache_key_payload(),
             "response": {"text": "same", "tool_calls": [], "stop_reason": "end_turn"}}
        ) + "\n"
        a = Path(self.dir.name) / "a.jsonl"; a.write_text(payload)
        b = Path(self.dir.name) / "b.jsonl"; b.write_text(payload)

        pa, pb = ReplayProvider.from_file(a), ReplayProvider.from_file(b)
        self.assertEqual(pa.fingerprint, pb.fingerprint)
        CachingProvider(pa, self.cache, owns_cache=False).complete(req)
        wrapped = CachingProvider(pb, self.cache, owns_cache=False)
        wrapped.complete(req)
        self.assertEqual(wrapped.hits, 1, "identical cassettes should still share cache entries")

    def test_modes(self):
        inner = CountingProvider()
        CachingProvider(inner, self.cache, mode="off").complete(req())
        self.assertEqual(self.cache.stats()["entries"], 0)

        read_only = CachingProvider(inner, self.cache, mode="read")
        read_only.complete(req())
        self.assertEqual(self.cache.stats()["entries"], 0, "read mode must not write")

        rw = CachingProvider(inner, self.cache, mode="rw")
        rw.complete(req())
        self.assertEqual(self.cache.stats()["entries"], 1)

        refresh = CachingProvider(CountingProvider(text="new"), self.cache, mode="refresh")
        self.assertEqual(refresh.complete(req()).text, "new", "refresh must ignore the stored value")

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            CachingProvider(CountingProvider(), self.cache, mode="maybe")

    def test_clear_and_stats(self):
        CachingProvider(CountingProvider(), self.cache).complete(req())
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assertEqual(self.cache.clear(), 1)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_a_corrupt_row_reads_as_a_miss(self):
        p = CachingProvider(CountingProvider(), self.cache)
        p.complete(req())
        with self.cache._lock:
            self.cache._conn.execute("UPDATE responses SET response = 'not json'")
            self.cache._conn.commit()
        self.assertEqual(p.complete(req()).text, "hello")

    def test_concurrent_writers_do_not_trip_sqlite(self):
        from concurrent.futures import ThreadPoolExecutor

        p = CachingProvider(CountingProvider(), self.cache)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: p.complete(req(sample_tag=str(i))), range(40)))
        self.assertEqual(self.cache.stats()["entries"], 40)


if __name__ == "__main__":
    unittest.main()
