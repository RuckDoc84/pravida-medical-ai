import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx

from benchmark_gateway_v02 import Config, create_app
from gateway_security import Store

ALIASES = {
    "lingsante-native": (False, None),
    "lingsante-r256": (True, 256),
    "lingsante-r1024": (True, 1024),
    "lingsante-thinking": (True, None),
}
CHAT = "/v1/chat/completions"
MOCK_MODEL = "/synthetic/model"


def response(prompt=9, completion=2):
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "A", "reasoning_content": "do not forward"},
            }
        ],
        "model": MOCK_MODEL,
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }


def request(alias="lingsante-native", **kwargs):
    return {
        "model": alias,
        "messages": [{"role": "user", "content": "Synthetic fixture"}],
        "max_tokens": 1100,
        **kwargs,
    }


class GatewayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.store = Store.initialize(Path(work.name).resolve() / "state" / "ledger.sqlite3")
        self.cid, self.token = self.store.issue()
        self.auth = {"Authorization": "Bearer " + self.token}
        self.config = Config(model_path=MOCK_MODEL, min_interval=0)

    def client(self, answer, count=lambda messages, thinking: 9, config=None):
        app = create_app(config or self.config, self.store, count, httpx.MockTransport(answer))
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")

    async def test_four_profiles_translate_and_sanitize(self):
        import json

        seen = []

        def answer(req):
            self.assertEqual(str(req.url), "http://127.0.0.1:8080/v1/chat/completions")
            self.assertNotIn("authorization", req.headers)
            seen.append(json.loads(req.content))
            return httpx.Response(200, json=response())

        async with self.client(answer) as client:
            self.assertEqual((await client.get("/health")).status_code, 401)
            self.assertEqual(
                {m["id"] for m in (await client.get("/v1/models", headers=self.auth)).json()["data"]},
                set(ALIASES),
            )
            for alias, (thinking, budget) in ALIASES.items():
                result = await client.post(CHAT, headers=self.auth, json=request(alias))
                self.assertEqual(result.status_code, 200, result.text)
                payload = seen[-1]
                self.assertEqual(payload["model"], self.config.model_path)
                self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": thinking})
                self.assertEqual(payload.get("reasoning_budget"), budget)
                self.assertEqual(
                    (payload["temperature"], payload["seed"], payload["stream"]), (0, 42, False)
                )
                self.assertEqual(result.json()["model"], alias)
                self.assertEqual(
                    result.json()["choices"][0]["message"], {"role": "assistant", "content": "A"}
                )
                self.assertNotIn(MOCK_MODEL, result.text)

    async def test_malformed_and_unsupported_inputs_never_forward(self):
        def answer(req):
            self.fail("Rejected request was forwarded")

        cases = [b"{", b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b'{"x":"\\ud800"}', b'{"x":"\xff"}']
        async with self.client(answer) as client:
            for content in cases:
                with self.subTest(content=content):
                    result = await client.post(
                        CHAT, headers={**self.auth, "Content-Type": "application/json"}, content=content
                    )
                    self.assertEqual(result.status_code, 400)
            for kwargs in (
                {"tools": []},
                {"adapter": "x"},
                {"stream": True},
                {"seed": 1},
                {"max_tokens": 2, "max_completion_tokens": 3},
                {"messages": [{"role": "tool", "content": "x"}]},
                {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            ):
                with self.subTest(kwargs=kwargs):
                    self.assertEqual(
                        (await client.post(CHAT, headers=self.auth, json=request(**kwargs))).status_code,
                        400,
                    )
            result = await client.post(
                CHAT, headers={**self.auth, "Content-Type": "text/plain"}, content=b"{}"
            )
            self.assertEqual(result.status_code, 415)
            result = await client.post(
                CHAT, headers={**self.auth, "Content-Type": "application/json"}, content=b" " * 262145
            )
            self.assertEqual(result.status_code, 413)

    async def test_token_mismatch_latches_and_survives_new_application(self):
        async with self.client(lambda req: httpx.Response(200, json=response(prompt=10))) as client:
            result = await client.post(CHAT, headers=self.auth, json=request())
            self.assertEqual(result.status_code, 502)
        self.assertEqual(self.store.status()[0]["state"], "uncertain")
        async with self.client(lambda req: self.fail("latched request forwarded")) as client:
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 503)
            self.assertEqual(
                (await client.get("/health", headers=self.auth)).json()["status"], "review_required"
            )

    async def test_wall_deadline_fails_closed(self):
        async def answer(req):
            await asyncio.sleep(1)

        config = Config(model_path=MOCK_MODEL, min_interval=0, upstream_deadline=0.02)
        async with self.client(answer, config=config) as client:
            self.assertEqual((await client.post(CHAT, headers=self.auth, json=request())).status_code, 504)
        self.assertEqual(self.store.status()[0]["state"], "uncertain")
