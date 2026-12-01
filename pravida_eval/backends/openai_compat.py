"""OpenAI-compatible chat-completions client (stdlib only).

Safety: the endpoint must be explicitly allow-listed (default: loopback only) and must not be in
`deny_endpoints` (put the production LingSante server/gateway URL here). Checked before any I/O.
Credentials: read only from the env var named in `api_key_env` (default none); never logged.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .base import Backend, EndpointNotAllowed, GenRequest, GenResponse, TransportError

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PRODUCTION_ENGINE_PORT = (
    8080  # resident LingSante v0.3 engine (benchmark_gateway_v02.py:23; production_acceptance.py:21)
)


class OpenAICompatBackend(Backend):
    name = "openai_compatible"
    _allow_production_engine = False  # only PravidaEngineV03DirectBackend, behind an explicit owner flag

    def __init__(
        self,
        base_url: str,
        model: str,
        allow_hosts: list[str] | None = None,
        deny_endpoints: list[str] | None = None,
        timeout_s: float = 600.0,
        max_tokens_field: str = "max_tokens",
        thinking_switch: dict | None = None,
        controller_fields: dict | None = None,
        extra_body: dict | None = None,
        api_key_env: str | None = None,
        send_seed: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.allow_hosts = set(allow_hosts or LOOPBACK)
        self.deny_endpoints = [d.rstrip("/") for d in (deny_endpoints or [])]
        self.timeout_s = timeout_s
        self.max_tokens_field = max_tokens_field
        # e.g. {"off": {"chat_template_kwargs": {"enable_thinking": false}}, "on": {...}} — MUST be verified per backend
        self.thinking_switch = thinking_switch or {}
        # maps reasoning_controller keys to request fields, e.g. {"reasoning_budget_tokens": "thinking_budget"} — gateway-specific, UNVERIFIED
        self.controller_fields = controller_fields
        self.extra_body = extra_body or {}
        self.api_key_env = api_key_env
        self.send_seed = send_seed
        self._check_endpoint()

    def _check_endpoint(self):
        u = urlparse(self.base_url)
        if u.scheme != "http":
            raise EndpointNotAllowed("only plain http to a loopback host is allowed")
        host = (u.hostname or "").lower()
        for d in self.deny_endpoints:
            du = urlparse(d)
            if self.base_url.startswith(d) or (
                (du.hostname or "").lower() == host and (du.port or 0) == (u.port or 0)
            ):
                raise EndpointNotAllowed(f"endpoint {self.base_url} is deny-listed (production)")
        if (u.port == PRODUCTION_ENGINE_PORT and host in LOOPBACK) and not self._allow_production_engine:
            raise EndpointNotAllowed("127.0.0.1:8080 is the resident production engine; use the gateway")
        if host not in self.allow_hosts:
            raise EndpointNotAllowed(f"host {host!r} not in allow_hosts {sorted(self.allow_hosts)}")

    def describe(self):
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "max_tokens_field": self.max_tokens_field,
            "thinking_switch": self.thinking_switch,
            "controller_fields": self.controller_fields,
            "extra_body": self.extra_body,
            "send_seed": self.send_seed,
        }

    def build_body(self, req: GenRequest) -> dict:
        body = {
            "model": self.model,
            "messages": req.messages,
            "temperature": req.temperature,
            "top_p": req.top_p,
            self.max_tokens_field: req.max_completion_tokens,
            "stream": False,
        }
        if self.send_seed and req.seed is not None:
            body["seed"] = req.seed
        body.update(json.loads(json.dumps(self.extra_body)))
        sw = self.thinking_switch.get(req.thinking)
        if req.thinking in ("on", "off", "controlled") and sw is None and self.thinking_switch:
            raise ValueError(f"no thinking_switch configured for mode {req.thinking!r}")
        if sw:
            for k, v in sw.items():
                if isinstance(v, dict) and isinstance(body.get(k), dict):
                    body[k] = {**body[k], **v}
                else:
                    body[k] = v
        if req.reasoning_controller:
            if self.controller_fields is None:
                raise NotImplementedError(
                    "reasoning controller requested but controller_fields not configured; "
                    "verify the v0.2 gateway's controller API first"
                )
            for ck, field in self.controller_fields.items():
                body[field] = req.reasoning_controller[ck]
        return body

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            headers["Authorization"] = "Bearer " + os.environ[self.api_key_env]
        r = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                raise TransportError(f"HTTP {e.code}") from e
            raise
        except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as e:
            raise TransportError(str(e)) from e

    def generate(self, req: GenRequest) -> GenResponse:
        body = self.build_body(req)
        t0 = time.perf_counter()
        out = self._post("/v1/chat/completions", body)
        dt = time.perf_counter() - t0
        ch = (out.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = out.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return GenResponse(
            content=msg.get("content"),
            reasoning_content=msg.get("reasoning_content") or msg.get("reasoning"),
            finish_reason=ch.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
            latency_s=dt,
            raw_meta={
                "model": out.get("model"),
                "system_fingerprint": out.get("system_fingerprint"),
                "id": out.get("id"),
            },
        )


class MLXLMServerBackend(OpenAICompatBackend):
    """mlx_lm.server (ml-explore/mlx-lm). Accepts max_completion_tokens/max_tokens, seed, chat_template_kwargs
    (read from mlx_lm/server.py at commit 6fe0ce48). Upstream: 'not recommended for production'."""

    name = "mlx_lm_server"

    def __init__(self, base_url="http://127.0.0.1:8090", **kw):
        kw.setdefault("max_tokens_field", "max_completion_tokens")
        kw.setdefault(
            "thinking_switch",
            {
                "off": {"chat_template_kwargs": {"enable_thinking": False}},
                "on": {"chat_template_kwargs": {"enable_thinking": True}},
            },
        )
        super().__init__(base_url=base_url, **kw)


class LlamaCppServerBackend(OpenAICompatBackend):
    """llama.cpp llama-server. cache_prompt disabled: upstream README states it can cause nondeterministic results.
    Thinking budget is a server flag (--reasoning-budget), so it must be recorded from server config, not per request."""

    name = "llama_cpp_server"

    def __init__(self, base_url="http://127.0.0.1:8081", **kw):
        eb = dict(kw.pop("extra_body", {}) or {})
        eb.setdefault("cache_prompt", False)
        kw["extra_body"] = eb
        kw.setdefault(
            "thinking_switch",
            {
                "off": {"chat_template_kwargs": {"enable_thinking": False}},
                "on": {"chat_template_kwargs": {"enable_thinking": True}},
            },
        )
        super().__init__(base_url=base_url, **kw)
