"""Adapter for this repository's research gateway (`benchmark_gateway_v02.py`) and, only when explicitly
authorized, the frozen v0.3 engine it fronts.

Facts taken from the gateway source (develop @ 50a5430):
- Profiles are selected by model ALIAS, not by request fields: `lingsante-native` (thinking off),
  `lingsante-r256` / `lingsante-r1024` (thinking on + controller budget), `lingsante-thinking` (thinking on, no
  controller) — benchmark_gateway_v02.py:24-29.
- Accepted fields only: model, messages, max_tokens | max_completion_tokens (not both), temperature, seed,
  stream, top_p, n — :30-42, :197-199. Sampling must be n=1, seed=42, temperature=0, top_p=1 — :188-196.
- Controlled aliases need cap >= budget + 33; cap <= --max-completion (default 4096, hard max 8192) — :199-206, :54, :66.
- Gateway forwards to http://127.0.0.1:8080 with chat_template_kwargs.enable_thinking and reasoning_budget — :23,
  :207-218. Response carries content + usage only (no reasoning text, no reasoning-token count) — :294-307.
- Bearer auth on every route — :320-330. One request at a time; min 0.25 s between admissions — :58, :61, :386.
"""

from __future__ import annotations

import json
import os
import stat
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .base import (
    Backend,
    EndpointNotAllowed,
    FatalBackendError,
    GenRequest,
    GenResponse,
    NonRetryableFailure,
    TransportError,
)
from .openai_compat import OpenAICompatBackend

GATEWAY_ALIASES = {
    "lingsante-native": (False, None),
    "lingsante-r256": (True, 256),
    "lingsante-r1024": (True, 1024),
    "lingsante-thinking": (True, None),
}
CONTROLLED_MARGIN = 33  # benchmark_gateway_v02.py:204
GATEWAY_SEED = 42  # benchmark_gateway_v02.py:190
ENGINE_PORT = 8080
ENGINE_URL = f"http://127.0.0.1:{ENGINE_PORT}"


def read_bearer_file(path: str) -> str:
    """Bearer comes from an owner-created 0600 file; never from argv, env dumps or config JSON (SECURITY.md:11)."""
    st = os.stat(path)
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise PermissionError("bearer file must not be group/world accessible (chmod 600)")
    with open(path, encoding="ascii") as f:
        tok = f.read().strip()
    if not tok or any(c.isspace() for c in tok):
        raise ValueError("malformed bearer file")
    return tok


class PravidaGatewayV02Backend(Backend):
    name = "pravida_gateway_v02"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        bearer_file: str | None = None,
        gateway_max_completion: int = 4096,
        timeout_s: float = 960.0,
        min_interval_s: float = 0.35,
        _bearer: str | None = None,
    ):
        u = urlparse(base_url)
        if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or u.path not in ("", "/"):
            raise EndpointNotAllowed("gateway must be http://127.0.0.1:<port> (SECURITY.md:3)")
        if u.port == ENGINE_PORT:
            raise EndpointNotAllowed("port 8080 is the resident engine, not the gateway")
        self.base_url = base_url.rstrip("/")
        self.bearer_file = bearer_file
        self._bearer = _bearer  # tests only
        self.gateway_max_completion = gateway_max_completion
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def describe(self):
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "gateway_max_completion": self.gateway_max_completion,
            "seed": GATEWAY_SEED,
            "aliases": GATEWAY_ALIASES,
            "auth": "bearer file (not recorded)",
        }

    def build_body(self, req: GenRequest) -> dict:
        alias = req.alias
        if alias not in GATEWAY_ALIASES:
            raise ValueError(f"profile has no valid gateway alias: {alias!r}")
        thinking, budget = GATEWAY_ALIASES[alias]
        if req.reasoning_controller and req.reasoning_controller.get("reasoning_budget_tokens") != budget:
            raise ValueError("profile reasoning budget does not match gateway alias")
        cap = req.max_completion_tokens
        if not 1 <= cap <= self.gateway_max_completion:
            raise ValueError(f"cap {cap} outside gateway limit 1..{self.gateway_max_completion}")
        if budget is not None and cap < budget + CONTROLLED_MARGIN:
            raise ValueError(f"controlled alias requires cap >= {budget + CONTROLLED_MARGIN}")
        if req.temperature != 0 or req.top_p != 1 or req.seed != GATEWAY_SEED:
            raise ValueError("gateway accepts only temperature=0, top_p=1, seed=42")
        return {
            "model": alias,
            "messages": req.messages,
            "max_completion_tokens": cap,
            "temperature": 0,
            "top_p": 1,
            "seed": GATEWAY_SEED,
            "n": 1,
            "stream": False,
        }

    def _token(self):
        if self._bearer:
            return self._bearer
        if not self.bearer_file:
            raise FatalBackendError("no bearer_file configured")
        return read_bearer_file(self.bearer_file)

    def generate(self, req: GenRequest) -> GenResponse:
        body = self.build_body(req)
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        data = json.dumps(body).encode()
        r = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._token()},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(r, timeout=self.timeout_s) as resp:
                out = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise classify_gateway_error(e.code, msg) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise TransportError(f"connection: {type(e).__name__}") from None
        finally:
            self._last = time.monotonic()
        dt = time.perf_counter() - t0
        ch = out["choices"][0]
        usage = out.get("usage") or {}
        return GenResponse(
            content=ch["message"].get("content"),
            reasoning_content=None,
            finish_reason=ch.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=None,
            latency_s=dt,
            raw_meta={"model": out.get("model"), "id": out.get("id")},
        )


def classify_gateway_error(code: int, msg: str) -> Exception:
    """Map gateway denials (benchmark_gateway_v02.py, gateway_security.py) to scheduler actions."""
    if code == 429 and msg == "Request rate exceeded":
        return TransportError(f"HTTP 429 {msg}")  # transient: retry with backoff
    if code == 429 and msg == "Inference server busy":
        # another client (e.g. HospitalBench via the same gateway) holds the single slot: stop, do not
        # convert the item into an ITT "missing"; resume when the guard is clear.
        return FatalBackendError("HTTP 429 Inference server busy (overlapping workload)")
    if code == 429:  # "Credential allocation exhausted"
        return FatalBackendError(f"HTTP 429 {msg}")
    if code in (401, 400, 413, 415, 408):
        return FatalBackendError(f"HTTP {code} {msg}")  # config/auth problem: stop the run
    if code == 503:  # operator-review latch / state unavailable
        return FatalBackendError(f"HTTP 503 {msg}")
    if code == 504:
        # accepted request hit the upstream deadline; the engine may still be working (SECURITY.md:13).
        return FatalBackendError("HTTP 504 upstream deadline; verify backend idle before resuming")
    if code == 502:
        # may be deterministic content rejection (visible <think>/path in content, :278; mapped to 502 at :404) or backend failure.
        return NonRetryableFailure(f"HTTP 502 {msg}")
    return TransportError(f"HTTP {code} {msg}")


class PravidaEngineV03DirectBackend(OpenAICompatBackend):
    """Direct calls to the resident v0.3 engine on 127.0.0.1:8080, as Experiment 17A did
    (benchmarks/medmcqa/run_medmcqa_17a.py:26). DISABLED unless the owner explicitly authorizes it, because it bypasses
    the gateway's admission ledger (THREAT_MODEL.md:7)."""

    name = "pravida_engine_v03_direct"
    _allow_production_engine = True

    def __init__(self, model_path: str, owner_authorized_direct_engine: bool = False, **kw):
        if owner_authorized_direct_engine is not True:
            raise EndpointNotAllowed("direct engine access requires owner_authorized_direct_engine=true")
        kw.setdefault("max_tokens_field", "max_tokens")
        kw["thinking_switch"] = {
            "off": {"chat_template_kwargs": {"enable_thinking": False}},
            "on": {"chat_template_kwargs": {"enable_thinking": True}},
            "controlled": {"chat_template_kwargs": {"enable_thinking": True}},
        }
        kw["controller_fields"] = {
            "reasoning_budget_tokens": "reasoning_budget"
        }  # inference/pravida_medical_server_v03.py:52-65
        super().__init__(base_url=ENGINE_URL, model=model_path, **kw)
