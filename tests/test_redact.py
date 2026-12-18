import unittest

from tracebench.redact import Redactor


class TestRedaction(unittest.TestCase):
    def setUp(self):
        self.r = Redactor()

    def test_common_secrets_and_identifiers(self):
        cases = {
            "write to ops@example.com": "email",
            "key sk-abcdefghijklmnopqrstuvwx": "api_key",
            "token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345": "github_token",
            "AKIAIOSFODNN7EXAMPLE": "aws_key",
            "host 192.168.0.14": "ipv4",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz": "bearer",
        }
        for text, kind in cases.items():
            out, report = self.r.scrub(text)
            self.assertIn(f"[redacted:{kind}]", out, text)
            self.assertEqual(report.counts.get(kind), 1, text)

    def test_card_numbers_are_luhn_checked_first(self):
        """An order id made of digits must survive. Over-redaction destroys the
        fixture it was meant to protect."""
        out, report = self.r.scrub("card 4111 1111 1111 1111 for order 1234567890123456")
        self.assertIn("[redacted:card]", out)
        self.assertIn("1234567890123456", out)
        self.assertEqual(report.counts.get("card"), 1)

    def test_walks_nested_structures(self):
        payload = {"a": ["x", {"b": "ops@example.com"}], "c": ("ops@example.com",), "n": 5, "ok": True}
        out, report = self.r.scrub(payload)
        self.assertEqual(out["a"][1]["b"], "[redacted:email]")
        self.assertEqual(out["c"][0], "[redacted:email]")
        self.assertEqual(out["n"], 5)
        self.assertIs(out["ok"], True)
        self.assertEqual(report.total, 2)

    def test_allowlist_keeps_deliberate_fixtures(self):
        r = Redactor(allow=[r"noreply@example\.test"])
        out, _ = r.scrub("noreply@example.test and real@corp.com")
        self.assertIn("noreply@example.test", out)
        self.assertIn("[redacted:email]", out)

    def test_report_summary_is_readable(self):
        _, report = self.r.scrub("a@b.com and c@d.com")
        self.assertEqual(report.total, 2)
        self.assertIn("email:2", report.summary())
        self.assertEqual(Redactor().scrub("nothing here")[1].summary(), "nothing redacted")

    def test_empty_and_non_string_values_are_untouched(self):
        self.assertEqual(self.r.text(""), "")
        self.assertEqual(self.r.value(None), None)
        self.assertEqual(self.r.value(12), 12)


if __name__ == "__main__":
    unittest.main()
