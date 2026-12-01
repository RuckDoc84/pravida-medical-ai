import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from pravida_eval.backends import (
    EndpointNotAllowed,
    FatalBackendError,
    GenRequest,
    LlamaCppServerBackend,
    MLXLMServerBackend,
    NonRetryableFailure,
    OpenAICompatBackend,
    PravidaEngineV03DirectBackend,
    PravidaGatewayV02Backend,
    TransportError,
    make_backend,
)
from pravida_eval.backends.pravida_gateway import classify_gateway_error, read_bearer_file
from pravida_eval.prompts import load_profiles

SYNTHETIC_TOKEN = "synthetic-test-token"  # not a credential; only accepted by the in-test fake server
MSG = [{"role": "user", "content": "q"}]


def _req(name, **kw):
    p = load_profiles()["profiles"][name]
    base = dict(
        messages=MSG,
        max_completion_tokens=p["max_completion_tokens"],
        thinking=p["thinking"],
        reasoning_controller=p.get("reasoning_controller"),
        alias=p.get("gateway_alias"),
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    base.update(kw)
    return GenRequest(**base)


class _Serve:
    def __init__(self, handler):
        self.srv = HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class GenericBackendTests(unittest.TestCase):
    def test_endpoint_allow_and_deny(self):
        with self.assertRaises(EndpointNotAllowed):
            OpenAICompatBackend(base_url="http://10.0.0.5:8000", model="m")
        with self.assertRaises(EndpointNotAllowed):
            OpenAICompatBackend(
                base_url="http://127.0.0.1:8000", model="m", deny_endpoints=["http://127.0.0.1:8000"]
            )
        OpenAICompatBackend(
            base_url="http://127.0.0.1:8001", model="m", deny_endpoints=["http://127.0.0.1:8000"]
        )

    def test_mlx_body_thinking_switch(self):
        b = MLXLMServerBackend(model="m", base_url="http://127.0.0.1:9")
        body = b.build_body(GenRequest(messages=MSG, max_completion_tokens=32, thinking="off"))
        self.assertEqual((body["max_completion_tokens"], body["temperature"], body["seed"]), (32, 0.0, 42))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        with self.assertRaises(ValueError):
            b.build_body(
                GenRequest(
                    messages=[],
                    max_completion_tokens=289,
                    thinking="controlled",
                    reasoning_controller={"reasoning_budget_tokens": 256},
                )
            )

    def test_controller_requires_verified_mapping(self):
        b = OpenAICompatBackend(base_url="http://127.0.0.1:9", model="m")
        with self.assertRaises(NotImplementedError):
            b.build_body(
                GenRequest(
                    messages=[],
                    max_completion_tokens=289,
                    thinking="controlled",
                    reasoning_controller={"reasoning_budget_tokens": 256},
                )
            )

    def test_llamacpp_disables_prompt_cache(self):
        b = LlamaCppServerBackend(model="m")
        self.assertIs(
            b.build_body(GenRequest(messages=[], max_completion_tokens=8, thinking="on"))["cache_prompt"],
            False,
        )

    def test_openai_client_retries_then_parses(self):
        calls = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if len(calls) == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                out = {
                    "id": "x",
                    "choices": [
                        {"message": {"content": "ANSWER: B", "reasoning": "r"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                }
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        s = _Serve(H)
        try:
            b = OpenAICompatBackend(base_url=s.url, model="m", timeout_s=5)
            req = GenRequest(messages=MSG, max_completion_tokens=16, thinking="off")
            with self.assertRaises(TransportError):
                b.generate(req)
            r = b.generate(req)
            self.assertEqual((r.content, r.reasoning_content, r.completion_tokens), ("ANSWER: B", "r", 4))
        finally:
            s.close()


class GatewayAdapterTests(unittest.TestCase):
    def setUp(self):
        self.gw = PravidaGatewayV02Backend(_bearer=SYNTHETIC_TOKEN, min_interval_s=0)

    def test_profiles_map_to_gateway_aliases_and_allowed_fields(self):
        allowed = {
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "seed",
            "stream",
            "top_p",
            "n",
        }  # benchmark_gateway_v02.py:30-42
        expect = {
            "P1_native_nonthinking": ("lingsante-native", 32),
            "P2_controlled_reasoning_256": ("lingsante-r256", 289),
            "P3_controlled_reasoning_1024": ("lingsante-r1024", 1057),
            "P4_native_thinking": ("lingsante-thinking", 4096),
            "C2_native_thinking_matched_289": ("lingsante-thinking", 289),
            "C3_native_thinking_matched_1057": ("lingsante-thinking", 1057),
        }
        for name, (alias, cap) in expect.items():
            with self.subTest(profile=name):
                body = self.gw.build_body(_req(name))
                self.assertLessEqual(set(body), allowed)
                self.assertEqual(
                    (body["model"], body["max_completion_tokens"], body["seed"]), (alias, cap, 42)
                )
                self.assertEqual(
                    (body["temperature"], body["top_p"], body["n"], body["stream"]), (0, 1, 1, False)
                )

    def test_gateway_rules_enforced_client_side(self):
        with self.assertRaises(ValueError):
            self.gw.build_body(_req("P2_controlled_reasoning_256", max_completion_tokens=288))
        with self.assertRaises(ValueError):
            self.gw.build_body(_req("P4_native_thinking", max_completion_tokens=8192))
        with self.assertRaises(ValueError):
            self.gw.build_body(_req("P1_native_nonthinking", seed=0))
        with self.assertRaises(ValueError):
            self.gw.build_body(_req("P1_native_nonthinking", alias=None))
        with self.assertRaises(ValueError):
            self.gw.build_body(_req("P2_controlled_reasoning_256", alias="lingsante-r1024"))

    def test_endpoint_restrictions(self):
        with self.assertRaises(EndpointNotAllowed):
            PravidaGatewayV02Backend(base_url="http://127.0.0.1:8080")
        with self.assertRaises(EndpointNotAllowed):
            PravidaGatewayV02Backend(base_url="http://10.1.2.3:8081")
        with self.assertRaises(EndpointNotAllowed):
            PravidaEngineV03DirectBackend(model_path="/m")
        with self.assertRaises(EndpointNotAllowed):
            make_backend({"kind": "pravida_engine_v03_direct", "model_path": "/m"})

    def test_error_classification(self):
        self.assertIsInstance(classify_gateway_error(429, "Inference server busy"), FatalBackendError)
        self.assertIsInstance(classify_gateway_error(429, "Request rate exceeded"), TransportError)
        self.assertIsInstance(
            classify_gateway_error(429, "Credential allocation exhausted"), FatalBackendError
        )
        for code in (400, 401, 413, 503, 504):
            self.assertIsInstance(classify_gateway_error(code, ""), FatalBackendError)
        self.assertIsInstance(
            classify_gateway_error(502, "Upstream response rejected"), NonRetryableFailure
        )

    def test_bearer_file_permissions(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bearer")
            with open(p, "w") as f:
                f.write(SYNTHETIC_TOKEN + "\n")
            os.chmod(p, 0o644)
            with self.assertRaises(PermissionError):
                read_bearer_file(p)
            os.chmod(p, 0o600)
            self.assertEqual(read_bearer_file(p), SYNTHETIC_TOKEN)

    def test_round_trip_against_fake_gateway(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.headers.get("Authorization"), body))
                if self.headers.get("Authorization") != "Bearer " + SYNTHETIC_TOKEN:
                    code, out = 401, {"error": {"message": "Authentication failed"}}
                elif len(seen) == 1:
                    code, out = 429, {"error": {"message": "Request rate exceeded"}}
                else:
                    code, out = (
                        200,
                        {
                            "id": "x",
                            "model": body["model"],
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "ANSWER: C"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 120, "total_tokens": 129},
                        },
                    )
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        s = _Serve(H)
        try:
            gw = PravidaGatewayV02Backend(
                base_url=s.url, _bearer=SYNTHETIC_TOKEN, min_interval_s=0, timeout_s=5
            )
            with self.assertRaises(TransportError):
                gw.generate(_req("P2_controlled_reasoning_256"))
            r = gw.generate(_req("P2_controlled_reasoning_256"))
            self.assertEqual((r.content, r.completion_tokens, r.reasoning_tokens), ("ANSWER: C", 120, None))
            self.assertEqual(seen[-1][1]["model"], "lingsante-r256")
            bad = PravidaGatewayV02Backend(base_url=s.url, _bearer="wrong", min_interval_s=0, timeout_s=5)
            with self.assertRaises(FatalBackendError):
                bad.generate(_req("P1_native_nonthinking"))
            self.assertNotIn(SYNTHETIC_TOKEN, json.dumps(gw.describe()))
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
