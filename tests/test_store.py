import os
import tempfile
import unittest
from pathlib import Path

from gateway_security import Denied, Store


class StoreTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name).resolve() / "state" / "ledger.sqlite3"
        self.store = Store.initialize(self.path)

    def test_reserve_then_rotate_with_same_quota(self):
        cid, token = self.store.issue(requests=1, inputs=10, completions=20)
        self.assertEqual(self.store.authenticate(token), cid)
        rid = self.store.reserve(token, "lingsante-native", 10, 20, 1)
        self.store.finish(rid, 12)
        replacement, new_token = self.store.rotate(cid)
        self.assertNotEqual(cid, replacement)
        with self.assertRaises(Denied) as revoked:
            self.store.authenticate(token)
        self.assertEqual(revoked.exception.status, 401)
        with self.assertRaises(Denied) as quota:
            Store(self.path).reserve(new_token, "lingsante-native", 1, 1, 1)
        self.assertEqual(quota.exception.status, 429)
        self.assertNotIn(token.encode(), self.path.read_bytes())
        self.assertNotIn(new_token.encode(), self.path.read_bytes())
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
