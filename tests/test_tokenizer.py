import hashlib
import json
import os
import unittest
from pathlib import Path

import httpx
import test_gateway
from test_gateway import CHAT, request, response

from gateway_tokenizer import CpuTokenizer

REAL_MODEL = os.environ.get("PRAVIDA_ACCEPTANCE_MODEL")
REFERENCE = os.environ.get("PRAVIDA_TOKENIZER_REFERENCE")


@unittest.skipUnless(REAL_MODEL and REFERENCE, "Local tokenizer acceptance requires both configured paths")
class TokenizerAcceptance(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        reference = Path(REFERENCE).read_bytes()
        if (
            hashlib.sha256(reference).hexdigest()
            != "a0204f0e4258eda50b1eabcba56b6f5420da788c8f682a05a134d787d739c779"
        ):
            raise ValueError("Reference digest mismatch")
        cls.reference = json.loads(reference)
        cls.tokenizer = CpuTokenizer(Path(REAL_MODEL))

    def test_native_fixture_token_id_hashes(self):
        self.assertEqual(len(self.reference["fixtures"]), 12)
        for row in self.reference["fixtures"]:
            with self.subTest(fixture=row["fixture"], thinking=row["enable_thinking"]):
                ids = self.tokenizer.ids(row["messages"], row["enable_thinking"])
                self.assertEqual(len(ids), row["token_count"])
                self.assertEqual(ids[-8:], row["last_token_ids"])
                self.assertEqual(
                    hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                    row["token_ids_sha256"],
                )

    async def test_exact_boundary_enforced(self):
        helper = test_gateway.GatewayTest()
        helper.addCleanup = self.addCleanup
        await helper.asyncSetUp()
        calls = []
        expected = 0

        def answer(req):
            calls.append(req)
            return httpx.Response(200, json=response(prompt=expected))

        async with helper.client(answer, count=self.tokenizer) as client:
            for thinking, alias in [(False, "lingsante-native"), (True, "lingsante-thinking")]:
                for expected in (16383, 16384, 16385):
                    with self.subTest(thinking=thinking, expected=expected):
                        body = request(alias)
                        for offset in range(12, 70):
                            text = " evidence" * (expected - offset)
                            body["messages"][0]["content"] = text
                            n = self.tokenizer(body["messages"], thinking)
                            if n == expected:
                                break
                            if n < expected:
                                break
                        self.assertEqual(n, expected)
                        before = len(calls)
                        result = await client.post(CHAT, headers=helper.auth, json=body)
                        self.assertEqual(result.status_code, 413 if expected > 16384 else 200, result.text)
                        self.assertEqual(len(calls) - before, int(expected <= 16384))
