"""Sequential execution with append-only checkpointing and resume.

Records go to <run_dir>/responses.jsonl, one per (profile, item) final outcome, keyed by manifest hash.
The runner never loads gold answers. A file named STOP in run_dir, a failed preflight guard, or an
exhausted budget ends the run cleanly after the current item.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .backends.base import Backend, FatalBackendError, GenRequest, NonRetryableFailure, TransportError
from .budget import ResourceBudget
from .hashing import sha256_text
from .io import append_jsonl, write_json
from .manifest import verify_manifest
from .prompts import prompt_fingerprint, render

RETRY_BACKOFF_S = (5.0, 30.0)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def completed_keys(path: Path, manifest_sha: str) -> set[tuple[str, str]]:
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn final line from a crash; item will be redone
            if r.get("manifest_sha256") != manifest_sha:
                raise RuntimeError("responses.jsonl contains records from a different manifest")
            done.add((r["profile"], r["item_id"]))
    return done


def run(
    manifest: dict,
    items: list[dict],
    backend: Backend,
    run_dir: Path,
    budget: ResourceBudget | None = None,
    guard: Callable[[], str | None] | None = None,
    guard_every: int = 10,
    sleep=time.sleep,
    backoff=RETRY_BACKOFF_S,
) -> dict:
    if not verify_manifest(manifest):
        raise ValueError("manifest hash mismatch (edited after freezing?)")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    msha = manifest["manifest_sha256"]
    mpath = run_dir / "manifest.json"
    if mpath.exists():
        if json.loads(mpath.read_text()).get("manifest_sha256") != msha:
            raise RuntimeError("run_dir belongs to a different manifest")
    else:
        write_json(mpath, manifest)
    by_id = {it["id"]: it for it in items}
    missing = [i for i in manifest["cohort"]["ids"] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} cohort ids not found in items")
    for it in items:
        if it["content_sha256"] is None:
            raise ValueError("item without content hash")
    out = run_dir / "responses.jsonl"
    events = run_dir / "events.jsonl"
    done = completed_keys(out, msha)
    budget = budget or ResourceBudget()
    append_jsonl(
        events, {"t": _now(), "event": "start", "already_done": len(done), "backend": backend.describe()}
    )
    stop_reason, n_new = None, 0
    for pname in manifest["execution"]["profile_order"]:
        prof = manifest["profiles"][pname]
        for iid in manifest["cohort"]["ids"]:
            if (pname, iid) in done:
                continue
            if (run_dir / "STOP").exists():
                stop_reason = "stop_file"
            elif r := budget.exceeded():
                stop_reason = f"budget:{r}"
            elif guard and n_new % guard_every == 0 and (g := guard()):
                stop_reason = f"guard:{g}"
            if stop_reason:
                break
            item = by_id[iid]
            msgs = render(item, prof["instruction"])
            req = GenRequest(
                messages=msgs,
                max_completion_tokens=prof["max_completion_tokens"],
                thinking=prof["thinking"],
                reasoning_controller=prof.get("reasoning_controller"),
                alias=prof.get("gateway_alias"),
                **manifest["decoding"],
            )
            attempts, resp, err = [], None, None
            for k in range(len(backoff) + 1):
                try:
                    resp = backend.generate(req)
                    attempts.append({"t": _now(), "ok": True})
                    break
                except NonRetryableFailure as e:
                    attempts.append({"t": _now(), "ok": False, "error": str(e), "retry": False})
                    break
                except FatalBackendError as e:
                    stop_reason = f"fatal_backend:{e}"
                    break
                except TransportError as e:
                    err = str(e)
                    attempts.append({"t": _now(), "ok": False, "error": err})
                    if k < len(backoff):
                        sleep(backoff[k])
            if resp is None and not stop_reason and attempts and attempts[-1].get("retry") is not False:
                # retries exhausted on a transport error: an infrastructure problem, not a model outcome.
                # Stop instead of recording an ITT "missing"; the item is retried on resume.
                stop_reason = f"transport_exhausted:{err}"
            if stop_reason:
                break  # nothing recorded for this item; it is retried on resume after the owner clears the cause
            rec = {
                "manifest_sha256": msha,
                "profile": pname,
                "item_id": iid,
                "item_content_sha256": item["content_sha256"],
                "prompt_sha256": prompt_fingerprint(msgs),
                "attempts": attempts,
                "status": "ok" if resp else "missing",
                "response": resp.to_dict() if resp else None,
                "content_sha256": sha256_text(resp.content) if resp and resp.content is not None else None,
            }
            append_jsonl(out, rec)
            budget.charge(resp.completion_tokens if resp else None)
            n_new += 1
        if stop_reason:
            break
    append_jsonl(events, {"t": _now(), "event": "end", "new_records": n_new, "stop_reason": stop_reason})
    return {"new_records": n_new, "stop_reason": stop_reason, "total_records": len(done) + n_new}
