"""The offline replay needs no service settings or network access."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_api


class ReviewAPISettings(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dotenv = Path(work.name) / ".env"
        for context in (patch.object(review_api, "DOTENV", self.dotenv),
                        patch.dict(os.environ, {}, clear=True)):
            context.start()
            self.addCleanup(context.stop)
        review_api.paid_api.cache_clear()
        self.addCleanup(review_api.paid_api.cache_clear)

    def test_explicit_origin_and_private_key(self):
        os.environ.update(LIBRARIAN_API_ORIGIN="https://api.example.org/",
                          LIBRARIAN_API_KEY="example-secret")
        api = review_api.paid_api()
        self.assertEqual(api.chat_url, "https://api.example.org/v1/chat/completions")
        self.assertEqual(api.pricing_url, "https://api.example.org/api/pricing")
        self.assertNotIn(api.key, repr(api))

    def test_no_implicit_destination_or_mixed_sources(self):
        with self.assertRaises(RuntimeError):
            review_api.paid_api()
        self.dotenv.write_text('LIBRARIAN_API_ORIGIN=https://example.org\n'
                               'LIBRARIAN_API_KEY="file-key"\n', encoding="utf-8-sig")
        with patch.dict(os.environ, LIBRARIAN_API_ORIGIN="https://other.example.org"):
            with self.assertRaises(RuntimeError):
                review_api.paid_api()
        self.assertEqual(review_api.paid_api().key, "file-key")

    def test_invalid_origins_fail_before_network_access(self):
        os.environ["LIBRARIAN_API_KEY"] = "example-secret"
        for origin in ("http://example.org", "https://example.org/v1",
                       "https://user@example.org", "https://example.org:abc",
                       "https://example.org?x=1", "https://example.org#fragment"):
            with self.subTest(origin=origin), self.assertRaises(RuntimeError):
                os.environ["LIBRARIAN_API_ORIGIN"] = origin
                review_api.paid_api()
