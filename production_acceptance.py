"""One-shot local four-profile acceptance. Never stops or reconfigures the resident engine."""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from benchmark_gateway_v02 import CHAT, PROFILES
from gateway_security import Store
from gateway_tokenizer import CpuTokenizer


def preflight(client):
    upstream = client.get("http://127.0.0.1:8080/health", timeout=5)
    if upstream.status_code != 200 or upstream.json().get("status") != "ok":
        raise RuntimeError("Resident engine health check failed")
    result = subprocess.run(
        ["lsof", "-nP", "-iTCP:8080", "-Fpcn"], capture_output=True, check=True, text=True
    )
    pids = [line[1:] for line in result.stdout.splitlines() if line.startswith("p")]
    sockets = [line[1:] for line in result.stdout.splitlines() if line.startswith("n")]
    if len(pids) != 1 or sockets != ["127.0.0.1:8080"]:
        raise RuntimeError("Unexpected engine socket or existing live engine connection")
    ps = subprocess.check_output(["ps", "-axo", "pid,comm,args"], text=True)
    for line in ps.splitlines():
        if re.search(r"\b(?:python[^\s]*|Python)\b", line) and re.search(
            r"/(?:run_medmcqa_[^\s/]+|benchmark_[^\s/]+|medmcqa_[^\s/]+|test_gateway_production)\.py\b",
            line,
        ):
            if "production_acceptance.py" not in line:
                raise RuntimeError("A named local benchmark appears active")
    return pids[0]


def run(model):
    os.umask(0o077)
    caps = (64, 384, 1100, 1024)
    prompts = (
        "Which number is even? A. 2 B. 3 C. 5 D. 7.",
        "Which item is a unit of time? A. Liter B. Second C. Gram D. Meter.",
        "Which number is greater than 10? A. 2 B. 6 C. 12 D. 4.",
        "Which object normally tells time? A. Chair B. Plate C. Watch D. Pillow.",
    )
    cpu = CpuTokenizer(model)
    with (
        httpx.Client(trust_env=False) as http,
        tempfile.TemporaryDirectory(prefix="pravida-v02-accept-") as tmp,
    ):
        pid = preflight(http)
        db = Path(tmp).resolve() / "state" / "ledger.sqlite3"
        store = Store.initialize(db)
        _, token = store.issue(valid_seconds=1800, requests=4, inputs=4096, completions=sum(caps))
        auth = {"Authorization": "Bearer " + token}
        address = "http://127.0.0.1:8081"
        with (Path(tmp) / "gateway.log").open("wb") as log:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "benchmark_gateway_v02.py",
                    "--db",
                    str(db),
                    "--model-path",
                    str(model),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            results = []
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and worker.poll() is None:
                    try:
                        health = http.get(address + "/health", headers=auth, timeout=1)
                        if health.status_code == 200 and health.json()["status"] == "ok":
                            break
                    except httpx.HTTPError:
                        time.sleep(0.08)
                else:
                    raise RuntimeError("Temporary gateway failed readiness")
                listener = subprocess.check_output(
                    ["lsof", "-nP", "-a", "-p", str(worker.pid), "-iTCP:8081", "-sTCP:LISTEN", "-Fn"],
                    text=True,
                )
                if [line[1:] for line in listener.splitlines() if line.startswith("n")] != [
                    "127.0.0.1:8081"
                ]:
                    raise RuntimeError("Temporary gateway listener is not verified loopback")
                if http.get(address + "/v1/models", timeout=5).status_code != 401:
                    raise RuntimeError("Unexpected unauthenticated gateway discovery")
                found = http.get(address + "/v1/models", headers=auth, timeout=5).json()["data"]
                if set(PROFILES) != {r["id"] for r in found}:
                    raise RuntimeError("Unexpected model aliases")
                for alias, cap, question in zip(PROFILES, caps, prompts, strict=True):
                    print("Running " + alias, file=sys.stderr, flush=True)
                    if preflight(http) != pid:
                        raise RuntimeError("Resident engine process changed")
                    messages = [
                        {
                            "role": "user",
                            "content": f"Fixture {secrets.token_hex(4)}. "
                            f"{question} Answer with the option letter only.",
                        }
                    ]
                    predicted = cpu(messages, PROFILES[alias][0])
                    start = time.monotonic()
                    resp = http.post(
                        address + CHAT,
                        headers=auth,
                        json={
                            "model": alias,
                            "messages": messages,
                            "max_tokens": cap,
                            "stream": False,
                            "temperature": 0,
                            "seed": 42,
                        },
                        timeout=910,
                    )
                    if resp.status_code != 200:
                        raise RuntimeError(
                            f"{alias}: gateway returned HTTP {resp.status_code}; stop acceptance"
                        )
                    obj = resp.json()
                    choice = obj["choices"][0]
                    usage = obj["usage"]
                    content = choice["message"]["content"]
                    rid = obj["id"].removeprefix("chatcmpl-")
                    if (
                        obj["model"] != alias
                        or len(obj["choices"]) != 1
                        or choice["message"]["role"] != "assistant"
                        or set(choice["message"]) != {"role", "content"}
                        or str(model) in resp.text
                        or usage["prompt_tokens"] != predicted
                        or usage["completion_tokens"] > cap
                        or usage["total_tokens"] != predicted + usage["completion_tokens"]
                    ):
                        raise RuntimeError(f"{alias}: invalid sanitized response or token mismatch")
                    with store.transaction() as ledger:
                        record = ledger.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
                        if (
                            record is None
                            or record["state"] != "complete"
                            or record["profile"] != alias
                            or record["input_tokens"] != predicted
                            or record["completion_limit"] != cap
                            or record["actual_completion"] != usage["completion_tokens"]
                        ):
                            raise RuntimeError(f"{alias}: audit reconciliation failed")
                    results.append(
                        {
                            "profile": alias,
                            "http_status": resp.status_code,
                            "finish_reason": choice["finish_reason"],
                            "visible_content": bool(content and content.strip()),
                            "prompt_tokens": predicted,
                            "completion_tokens": usage["completion_tokens"],
                            "reserved_completion_tokens": cap,
                            "elapsed_seconds": round(time.monotonic() - start, 3),
                        }
                    )
                    time.sleep(0.3)
                quota = store.credentials()[0]
                if (
                    quota["requests"] != 4
                    or quota["inputs"] != sum(r["prompt_tokens"] for r in results)
                    or quota["completions"] != sum(caps)
                    or store.status()
                ):
                    raise RuntimeError("Aggregate quota or idle state mismatch")
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=14)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait(timeout=4)
                if preflight(http) != pid:
                    raise RuntimeError("Resident engine changed after test")
                check = subprocess.run(["lsof", "-nP", "-iTCP:8081", "-sTCP:LISTEN"], capture_output=True)
                if check.stdout:
                    raise RuntimeError("Temporary gateway port still occupied")
    return {
        "resident_pid_before_and_after": int(pid),
        "server_healthy_after": True,
        "temporary_gateway_closed": True,
        "external_access_enabled": False,
        "clinical_validation": False,
        "results": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-path", required=True, type=Path)
    cli.add_argument("--confirm-no-other-benchmark", action="store_true", required=True)
    print(json.dumps(run(cli.parse_args().model_path.resolve(strict=True)), indent=2))
