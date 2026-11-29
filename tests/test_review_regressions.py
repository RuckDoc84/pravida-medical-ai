import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import httpx
import test_gateway
from test_gateway import CHAT, request, response

from gateway_security import Store


class ReviewedAdmission(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fixture = test_gateway.GatewayTest()
        self.fixture.addCleanup = self.addCleanup
        await self.fixture.asyncSetUp()

    async def test_authenticated_body_cannot_cross_a_later_process_fault(self):
        arrived, release = asyncio.Event(), asyncio.Event()
        ledger = self.fixture.store
        body = json.dumps(request()).encode()
        headers = {
            **self.fixture.auth,
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        }

        async def waiting():
            arrived.set()
            await release.wait()
            yield body

        def backend(req):
            return httpx.Response(200, json=response())

        async with self.fixture.client(backend) as client:
            task = asyncio.create_task(client.post(CHAT, headers=headers, content=waiting()))
            try:
                await asyncio.wait_for(arrived.wait(), timeout=2)
                ledger.path.chmod(0o640)
                result = await client.get("/health", headers=self.fixture.auth)
                self.assertEqual(result.status_code, 503)
            finally:
                ledger.path.chmod(0o600)
                release.set()
            self.assertEqual((await asyncio.wait_for(task, timeout=2)).status_code, 503)
        self.assertEqual(ledger.credentials()[0]["requests"], 0)

    async def test_reject_body_that_finishes_after_cutoff_without_timer_callback(self):
        body = json.dumps(request()).encode()
        headers = {
            **self.fixture.auth,
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        }

        async def late_inline():
            time.sleep(0.03)  # Intentionally block the loop so its scheduled timer cannot run.
            yield body

        cfg = replace(self.fixture.config, body_deadline=0.01)
        async with self.fixture.client(
            lambda req: httpx.Response(200, json=response()), config=cfg
        ) as client:
            self.assertEqual(
                (await client.post(CHAT, headers=headers, content=late_inline())).status_code, 408
            )
        self.assertEqual(self.fixture.store.credentials()[0]["requests"], 0)

    async def test_reject_backend_that_finishes_after_cutoff_without_timer_callback(self):
        def late_inline(req):
            time.sleep(0.03)
            return httpx.Response(200, json=response())

        cfg = replace(self.fixture.config, upstream_deadline=0.01)
        async with self.fixture.client(late_inline, config=cfg) as client:
            self.assertEqual(
                (await client.post(CHAT, headers=self.fixture.auth, json=request())).status_code, 504
            )
        self.assertEqual(self.fixture.store.status()[0]["state"], "uncertain")

    async def test_unexpected_reported_model_sets_uncertainty(self):
        raw = response()
        raw["model"] = "/other/wrong/model"
        async with self.fixture.client(lambda req: httpx.Response(200, json=raw)) as client:
            result = await client.post(CHAT, headers=self.fixture.auth, json=request())
            self.assertEqual(result.status_code, 502)
            self.assertNotIn(raw["model"], result.text)
        self.assertEqual(self.fixture.store.status()[0]["state"], "uncertain")


class ReviewedLedger(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.outer = Path(work.name).resolve()
        self.store = Store.initialize(self.outer / "state" / "ledger.sqlite3")

    def test_delete_journal_connection_uses_extra_durability(self):
        with self.store.transaction() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")
            self.assertEqual(db.execute("PRAGMA synchronous").fetchone()[0], 3)
            if sys.platform == "darwin":
                self.assertEqual(db.execute("PRAGMA fullfsync").fetchone()[0], 1)

    def test_non_sticky_writable_ancestor_refused(self):
        self.outer.chmod(0o770)
        with self.assertRaises(PermissionError):
            self.store.status()

    @unittest.skipUnless(sys.platform == "darwin", "macOS extended ACL fixture")
    def test_allow_ace_on_ledger_refused_even_with_0600_mode(self):
        path = self.store.path
        subprocess.run(["/bin/chmod", "+a", "everyone allow read", str(path)], check=True)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        with self.assertRaises(PermissionError):
            self.store.status()

    @unittest.skipUnless(sys.platform == "darwin", "macOS extended ACL fixture")
    def test_allow_ace_on_ancestor_refused_even_with_0700_mode(self):
        subprocess.run(["/bin/chmod", "+a", "everyone allow delete_child", str(self.outer)], check=True)
        self.assertEqual(stat.S_IMODE(os.stat(self.outer).st_mode), 0o700)
        with self.assertRaises(PermissionError):
            self.store.status()
