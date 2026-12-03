"""pravida-eval CLI. All commands are deterministic except `run` (which calls a model backend)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import audit as audit_mod
from . import budget as budget_mod
from . import report, scoring
from .backends import GenRequest, make_backend
from .datasets.loader import benchmark_dir, load_answers, load_items
from .experiments import DECODING, DEFAULT_PROFILES, EXPERIMENTS, build_cohorts
from .hashing import sha256_file
from .io import write_json
from .manifest import build_manifest, freeze
from .prompts import load_profiles
from .scheduler import run as run_sched


def _load(p):
    return json.loads(Path(p).read_text())


def cmd_build_cohorts(a):
    bdir = benchmark_dir(a.benchmark_dir)
    for exp in EXPERIMENTS:
        c = build_cohorts(bdir, exp)
        p = Path(a.out) / c["benchmark"] / f"exp{exp}_{c['benchmark']}_cohorts.json"
        if p.exists() and not a.force:
            old = _load(p)
            same = (
                old["test"]["ids_sha256"] == c["test"]["ids_sha256"]
                and old["dev"]["ids_sha256"] == c["dev"]["ids_sha256"]
            )
            print(f"{p}: exists; rebuild {'IDENTICAL' if same else 'DIFFERS (frozen file kept)'}")
            if not same:
                sys.exit(2)
            continue
        write_json(p, c)
        print(f"wrote {p}: dev {c['dev']['ids_sha256'][:12]} test {c['test']['ids_sha256'][:12]}")


def _check_profiles_accepted(backend, names):
    """Reject at freeze time any profile the backend would refuse (e.g. gateway cap/alias rules)."""
    if not hasattr(backend, "build_body"):
        return
    profs = load_profiles()["profiles"]
    for n in names:
        pr = profs[n]
        req = GenRequest(
            messages=[{"role": "user", "content": "x"}],
            max_completion_tokens=pr["max_completion_tokens"],
            thinking=pr["thinking"],
            reasoning_controller=pr.get("reasoning_controller"),
            alias=pr.get("gateway_alias"),
            **DECODING,
        )
        try:
            backend.build_body(req)
        except (ValueError, NotImplementedError) as e:
            sys.exit(f"profile {n} not accepted by backend {backend.name}: {e}")


def cmd_freeze(a):
    bdir = benchmark_dir(a.benchmark_dir)
    e = EXPERIMENTS[a.experiment]
    coh = _load(a.cohorts)
    kind = a.purpose
    split = e["dev_split"] if kind == "dev" else e["test_split"]
    model_ref = _load(a.model_ref)
    backend_cfg = _load(a.backend_config)
    backend = make_backend(backend_cfg)
    _check_profiles_accepted(backend, a.profiles or DEFAULT_PROFILES)
    norm = bdir / "normalized"
    m = build_manifest(
        experiment_id=f"EXP{a.experiment}-{e['benchmark'].upper()}-{kind.upper()}-v{a.version}",
        benchmark=e["benchmark"],
        variant=e["variant"],
        split=split,
        cohort=coh[kind],
        items_file=norm / f"{e['variant']}.{split}.items.jsonl",
        answers_file=norm / f"{e['variant']}.{split}.answers.jsonl",
        profiles=a.profiles or DEFAULT_PROFILES,
        decoding=DECODING,
        model_ref=model_ref,
        backend_desc=backend.describe(),
        data_manifest_sha256=sha256_file(a.data_manifest) if a.data_manifest else None,
        purpose=kind,
    )
    freeze(m, Path(a.out))
    print(f"frozen {a.out} manifest_sha256={m['manifest_sha256']}")


def _guard_from_script(path):
    if not path:
        return None

    def g():
        r = subprocess.run([path], capture_output=True, text=True)
        return None if r.returncode == 0 else (r.stdout.strip() or f"exit {r.returncode}")[:300]

    return g


def cmd_run(a):
    m = _load(a.manifest)
    if m["purpose"] == "test" and not a.owner_approval_ref:
        sys.exit("Refusing test-cohort run without --owner-approval-ref (project-owner approval required).")
    bdir = benchmark_dir(a.benchmark_dir)
    items = load_items(bdir, m["variant"], m["split"])
    backend = make_backend(_load(a.backend_config))
    b = budget_mod.ResourceBudget(
        max_requests=a.max_requests, max_wall_s=a.max_wall_s, max_completion_tokens_total=a.max_tokens_total
    )
    out = run_sched(m, items, backend, Path(a.run_dir), budget=b, guard=_guard_from_script(a.guard))
    print(json.dumps(out))


def cmd_score(a):
    m = _load(Path(a.run_dir) / "manifest.json")
    bdir = benchmark_dir(a.benchmark_dir)
    items = {it["id"]: it for it in load_items(bdir, m["variant"], m["split"])}
    ans = load_answers(bdir, m["variant"], m["split"])
    res = scoring.score_run(Path(a.run_dir), m, ans, items)
    report.write(res, m, Path(a.run_dir) / "results")
    print((Path(a.run_dir) / "results" / "REPORT.md").read_text())


def cmd_audit(a):
    m = _load(Path(a.run_dir) / "manifest.json")
    bdir = benchmark_dir(a.benchmark_dir)
    norm = bdir / "normalized"
    items = {it["id"]: it for it in load_items(bdir, m["variant"], m["split"])}
    la = None
    if m["benchmark"] == "pubmedqa" and a.pubmedqa_ori:
        ori = _load(a.pubmedqa_ori)
        la = {f"pubmedqa-{k}": v["LONG_ANSWER"] for k, v in ori.items()}
    res = audit_mod.audit_run(
        Path(a.run_dir),
        m,
        items,
        norm / f"{m['variant']}.{m['split']}.items.jsonl",
        norm / f"{m['variant']}.{m['split']}.answers.jsonl",
        long_answers=la,
    )
    if a.data_manifest:
        res += audit_mod.audit_data(bdir, _load(a.data_manifest))
    s = audit_mod.summarize(res)
    write_json(Path(a.run_dir) / "results" / "audit.json", s)
    print(json.dumps({"passed": s["passed"], "n_checks": s["n_checks"], "failed": s["failed"]}, indent=1))
    sys.exit(0 if s["passed"] else 1)


def cmd_estimate(a):
    recs = scoring.load_responses(Path(a.run_dir))
    lat = [r["response"]["latency_s"] for r in recs if r.get("response")]
    by_prof = {}
    for r in recs:
        if r.get("response"):
            by_prof.setdefault(r["profile"], []).append(r["response"]["latency_s"])
    out = {
        "overall": budget_mod.estimate(lat, a.n_items, a.n_profiles),
        "per_profile_for_n_items": {p: budget_mod.estimate(v, a.n_items, 1) for p, v in by_prof.items()},
    }
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pravida-eval")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build-cohorts")
    p.add_argument("--benchmark-dir")
    p.add_argument("--out", default="benchmarks")
    p.add_argument("--force", action="store_true")
    p.set_defaults(f=cmd_build_cohorts)
    p = sp.add_parser("freeze")
    p.add_argument("--benchmark-dir")
    p.add_argument("--experiment", choices=list(EXPERIMENTS), required=True)
    p.add_argument("--purpose", choices=["dev", "test"], required=True)
    p.add_argument("--cohorts", required=True)
    p.add_argument("--model-ref", required=True)
    p.add_argument("--backend-config", required=True)
    p.add_argument("--data-manifest")
    p.add_argument("--profiles", nargs="*")
    p.add_argument("--version", default="1")
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_freeze)
    p = sp.add_parser("run")
    p.add_argument("--benchmark-dir")
    p.add_argument("--manifest", required=True)
    p.add_argument("--backend-config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-wall-s", type=float)
    p.add_argument("--max-tokens-total", type=int)
    p.add_argument("--guard", help="executable; non-zero exit = stop (e.g. overlapping workload)")
    p.add_argument("--owner-approval-ref")
    p.set_defaults(f=cmd_run)
    p = sp.add_parser("score")
    p.add_argument("--benchmark-dir")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(f=cmd_score)
    p = sp.add_parser("audit")
    p.add_argument("--benchmark-dir")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-manifest")
    p.add_argument("--pubmedqa-ori")
    p.set_defaults(f=cmd_audit)
    p = sp.add_parser("estimate")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--n-items", type=int, default=200)
    p.add_argument("--n-profiles", type=int, default=6)
    p.set_defaults(f=cmd_estimate)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
