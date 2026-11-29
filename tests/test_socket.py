import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx
from test_gateway import CHAT, request

from gateway_security import Store


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SocketTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name).resolve() / "state" / "ledger.sqlite3"
        self.store = Store.initialize(self.path)
        self.cid, self.token = self.store.issue(requests=2)
        self.headers = {"Authorization": "Bearer " + self.token}
        self.backend = free_port()
        self.backend_process = self.start(self.backend)
        self.port = free_port()
        self.gateway = self.start_gateway()
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}", headers=self.headers, trust_env=False, timeout=4
        )
        self.addCleanup(self.http.close)

    def start(self, port, *args):
        p = subprocess.Popen(
            [sys.executable, "-B", "tests/socket_worker.py", str(port), *args],
            env={**os.environ, "PYTHONPATH": str(Path.cwd())},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop, p)
        until = time.monotonic() + 6
        while time.monotonic() < until and p.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return p
            except OSError:
                time.sleep(0.025)
        self.fail(f"Disposable process failed to bind: {p.returncode}")

    @staticmethod
    def stop(p):
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)

    def start_gateway(self):
        return self.start(self.port, "--db", str(self.path), "--backend", str(self.backend))

    def send(self, extra, data):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=3)
        s.sendall(
            f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode()
            + b"Connection: close\r\nContent-Type: application/json\r\n"
            + f"Authorization: Bearer {self.token}\r\n".encode()
            + extra
            + b"\r\n"
            + data
        )
        return s

    def raw_status(self, headers, data=b""):
        with self.send(headers, data) as sock, sock.makefile("rb") as f:
            return int(f.readline(256).split()[1])

    def test_h11_framing_and_read_deadline(self):
        cases = (
            (b"Content-Length: 2\r\nContent-Length: 3\r\n", b"{}", 400),
            (b"Content-Length: nonsense\r\n", b"{}", 400),
            (b"Transfer-Encoding: chunked\r\n", b"0\r\n\r\n", 400),
            (b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n", b"0\r\n\r\n", 400),
            (b"Content-Length: 2\r\nAuthorization: Bearer invalid\r\n", b"{}", 400),
            (b"Content-Length: 262145\r\n", b"", 413),
            (b"Content-Length: 2\r\n", b"{", 408),
        )
        for headers, body, code in cases:
            with self.subTest(code=code, framing=headers):
                self.assertEqual(self.raw_status(headers, body), code)
        self.assertEqual(self.store.credentials()[0]["requests"], 0)
        self.assertEqual(self.http.post(CHAT, json=request()).status_code, 200)

    @staticmethod
    def wait_until(test, predicate):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            value = predicate()
            if value:
                return value
            time.sleep(0.02)
        test.fail("Timed out waiting for disposable mock state")

    def test_disconnect_after_reservation_restart_and_manual_clear(self):
        body = json.dumps(request(messages=[{"role": "user", "content": "wait"}])).encode()
        with self.send(f"Content-Length: {len(body)}\r\n".encode(), body):
            active = self.wait_until(self, self.store.status)
            self.assertEqual(active[0]["state"], "active")
            self.assertEqual(self.http.post(CHAT, json=request()).status_code, 429)
        self.gateway.kill()
        self.gateway.wait(timeout=4)
        self.gateway = self.start_gateway()
        self.assertEqual(self.http.post(CHAT, json=request()).status_code, 503)
        self.assertEqual(self.http.get("/health").json()["status"], "review_required")
        self.assertEqual(self.store.status()[0]["state"], "uncertain")
        self.stop(self.gateway)
        self.stop(self.backend_process)
        self.store.clear_offline(active[0]["id"])
        self.assertEqual(self.store.credentials()[0]["requests"], 1)
        self.assertEqual(self.store.credentials()[0]["completions"], 1100)

    def test_quota_persists_through_clean_gateway_restart(self):
        for _ in range(2):
            self.assertEqual(self.http.post(CHAT, json=request()).status_code, 200)
        self.stop(self.gateway)
        self.gateway = self.start_gateway()
        self.assertEqual(self.http.post(CHAT, json=request()).status_code, 429)
        self.assertEqual(self.store.credentials()[0]["requests"], 2)
