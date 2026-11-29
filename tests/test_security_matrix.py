from unittest.mock import patch

import httpx
import test_gateway
from test_gateway import CHAT, request, response


class SecurityMatrix(test_gateway.GatewayTest):
    # Do not rerun the base suite in this class.
    test_four_profiles_translate_and_sanitize = None
    test_malformed_and_unsupported_inputs_never_forward = None
    test_token_mismatch_latches_and_survives_new_application = None
    test_wall_deadline_fails_closed = None

    async def test_credentials_expired_revoked_invalid(self):
        async with self.client(lambda req: self.fail("Rejected credential forwarded")) as client:
            for token in ("wrong", self.token[:-1] + ("A" if self.token[-1] != "A" else "B")):
                with self.subTest(token_kind=len(token)):
                    self.assertEqual(
                        (
                            await client.post(
                                CHAT, headers={"Authorization": "Bearer " + token}, json=request()
                            )
                        ).status_code,
                        401,
                    )
            with patch("gateway_security.time.time", return_value=200):
                _, expired = self.store.issue(valid_seconds=1)
            self.assertEqual(
                (
                    await client.post(CHAT, headers={"Authorization": "Bearer " + expired}, json=request())
                ).status_code,
                401,
            )
            self.store.revoke(self.cid)
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 401)

    async def test_each_quota_dimension(self):
        async with self.client(lambda req: httpx.Response(200, json=response())) as client:
            for limits in ({"requests": 1}, {"inputs": 17}, {"completions": 2199}):
                with self.subTest(limits=limits):
                    _, token = self.store.issue(**limits)
                    hdr = {"Authorization": "Bearer " + token}
                    self.assertEqual(
                        (await client.post(CHAT, headers=hdr, json=request())).status_code, 200
                    )
                    self.assertEqual(
                        (await client.post(CHAT, headers=hdr, json=request())).status_code, 429
                    )
            self.assertEqual(
                (await client.post(CHAT, headers=self.auth, json=request(max_tokens=4097))).status_code, 400
            )

    async def test_bad_upstream_response_classes_fail_closed(self):
        class Oversized(httpx.AsyncByteStream):
            async def __aiter__(self):
                for _ in range(24):
                    yield b" " * 65536

        bogus = response(completion=1101)
        wrong_finish = response()
        wrong_finish["choices"][0]["finish_reason"] = "tool_calls"
        paths = response()
        paths["choices"][0]["message"]["content"] = "/Users/operator/config/private.txt"
        cache = response()
        cache["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        cases = [
            lambda: httpx.Response(200, content=b"{", headers={"Content-Type": "application/json"}),
            lambda: httpx.Response(200, stream=Oversized(), headers={"Content-Type": "application/json"}),
            lambda: httpx.Response(302, headers={"Location": "http://127.0.0.1:1/not-followed"}),
            lambda: httpx.Response(200, json=bogus),
            lambda: httpx.Response(200, json=wrong_finish),
            lambda: httpx.Response(200, json=paths),
            lambda: httpx.Response(200, json=cache),
        ]
        for i, produce in enumerate(cases):
            with self.subTest(case=i):
                async with self.client(lambda req, produce=produce: produce()) as client:
                    res = await client.post(CHAT, headers=self.auth, json=request())
                    self.assertEqual(res.status_code, 502)
                    self.assertNotIn("operator/config", res.text)
                    self.assertEqual(
                        (await client.post(CHAT, headers=self.auth, json=request())).status_code, 503
                    )
                run = self.store.status()[0]
                self.assertEqual(run["state"], "uncertain")
                self.store.clear_offline(run["id"])

    async def test_failed_audit_insert_rolls_back_quota_and_prevents_forwarding(self):
        with self.store.transaction() as db:
            db.execute(
                "CREATE TRIGGER fail_audit BEFORE INSERT ON runs BEGIN SELECT RAISE(ABORT,'disallowed'); END"
            )
        async with self.client(lambda req: self.fail("Unlogged request forwarded")) as client:
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 503)
            with self.store.transaction() as db:
                db.execute("DROP TRIGGER fail_audit")
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 503)
        self.assertEqual(self.store.credentials()[0]["requests"], 0)
        self.assertEqual(self.store.status(), ())

    async def test_failed_audit_finalization_preserves_unresolved_reservation(self):
        with self.store.transaction() as db:
            db.execute(
                "CREATE TRIGGER fail_audit BEFORE UPDATE ON runs BEGIN SELECT RAISE(ABORT,'disallowed'); END"
            )
        async with self.client(lambda req: httpx.Response(200, json=response())) as client:
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 503)
        self.assertEqual(self.store.credentials()[0]["requests"], 1)
        self.assertEqual(self.store.status()[0]["state"], "active")
        with self.store.transaction() as db:
            db.execute("DROP TRIGGER fail_audit")
        self.store.recover_on_startup()
        self.assertEqual(self.store.status()[0]["state"], "uncertain")

    async def test_missing_db_not_silently_recreated(self):
        self.store.path.unlink()
        async with self.client(lambda req: self.fail("Missing ledger forwarded")) as client:
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 503)
        self.assertFalse(self.store.path.exists())
