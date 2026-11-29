import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gateway_security import Store


class CredentialCli(unittest.TestCase):
    def test_cli_init_inspect_and_safe_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d).resolve() / "state" / "ledger.sqlite3"
            cmd = [sys.executable, "-B", "manage_gateway_credentials.py", "--db", str(db)]

            def run(*args):
                return subprocess.run(
                    [*cmd, *args], capture_output=True, text=True, env=os.environ.copy(), check=False
                )

            self.assertEqual(run("init").returncode, 0)
            self.assertNotEqual(run("issue").returncode, 0, "Non-TTY must not emit a new bearer")
            store = Store(db)
            cid, token = store.issue()
            rid = store.reserve(token, "lingsante-native", 1, 2, 1)
            row = run("list")
            self.assertEqual(row.returncode, 0, row.stderr)
            self.assertIn(cid, row.stdout)
            self.assertNotIn(token, row.stdout)
            self.assertNotIn("digest", row.stdout)
            self.assertIn(rid, run("status").stdout)
            self.assertNotEqual(run("clear", rid).returncode, 0)
            with store.operator_lock():
                self.assertNotEqual(run("clear", rid, "--confirmed-backend-idle").returncode, 0)
            self.assertEqual(run("clear", rid, "--confirmed-backend-idle").returncode, 0)
            self.assertEqual(store.status(), ())
            self.assertEqual(store.credentials()[0]["completions"], 2)
