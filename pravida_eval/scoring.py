"""Deterministic scoring of responses.jsonl against gold (the only module that reads answers)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from . import parsing, stats
from .datasets.loader import BENCHMARKS


def load_responses(run_dir: Path) -> list[dict]:
    out = []
    for line in open(Path(run_dir) / "responses.jsonl", encoding="utf-8"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def score_record(rec: dict, benchmark: str, gold: str, options: dict | None) -> dict:
    resp = rec.get("response")
    if rec["status"] == "missing" or resp is None:
        parses = {
            k: {"label": None, "status": "missing", "rule": k}
            for k in ("strict", "conservative", "exploratory")
        }
        truncated = False
    else:
        parses = parsing.parse_all(resp.get("content"), benchmark, options)
        truncated = resp.get("finish_reason") == "length"
    res = {
        "item_id": rec["item_id"],
        "profile": rec["profile"],
        "gold": gold,
        "status": rec["status"],
        "truncated": truncated,
        "parses": parses,
        "latency_s": resp.get("latency_s") if resp else None,
        "completion_tokens": resp.get("completion_tokens") if resp else None,
        "reasoning_tokens": resp.get("reasoning_tokens") if resp else None,
        "n_attempts": len(rec.get("attempts", [])),
    }
    for k, p in parses.items():
        # primary/ITT rule: truncated or missing or unparsed => incorrect
        res[f"correct_{k}"] = int((not truncated) and p["label"] == gold)
        res[f"correct_{k}_incl_truncated"] = int(p["label"] == gold)
    return res


def score_run(run_dir: Path, manifest: dict, answers: dict[str, str], items_by_id: dict[str, dict]) -> dict:
    bench = manifest["benchmark"]
    labels = BENCHMARKS[bench]["labels"]
    plan = manifest["stats_plan"]
    seed = plan["bootstrap_seed"]
    recs = load_responses(run_dir)
    latest = {}
    for r in recs:
        latest[(r["profile"], r["item_id"])] = r  # last record wins (should be unique; audit checks)
    ids = manifest["cohort"]["ids"]
    per_profile, vectors = {}, {}
    rows = []
    for p in manifest["profiles"]:
        scored = []
        for iid in ids:
            r = latest.get((p, iid))
            if r is None:
                scored.append(
                    {
                        "item_id": iid,
                        "profile": p,
                        "status": "not_run",
                        "gold": answers[iid],
                        "truncated": False,
                        "parses": {
                            k: {"label": None, "status": "not_run"}
                            for k in ("strict", "conservative", "exploratory")
                        },
                        **{f"correct_{k}": 0 for k in ("strict", "conservative", "exploratory")},
                        "latency_s": None,
                        "completion_tokens": None,
                        "reasoning_tokens": None,
                        "n_attempts": 0,
                    }
                )
            else:
                scored.append(
                    score_record(
                        r,
                        bench,
                        answers[iid],
                        items_by_id[iid].get("options") if bench == "medqa" else None,
                    )
                )
        rows.extend(scored)
        n = len(scored)
        run_n = sum(s["status"] == "ok" for s in scored)
        prim = [s[f"correct_{plan['primary_parser']}"] for s in scored]
        k = sum(prim)
        lat = [s["latency_s"] for s in scored if s["latency_s"] is not None]
        toks = [s["completion_tokens"] for s in scored if s["completion_tokens"] is not None]
        summary = {
            "n_cohort": n,
            "n_completed": run_n,
            "n_not_run": sum(s["status"] == "not_run" for s in scored),
            "n_missing": sum(s["status"] == "missing" for s in scored),
            "n_truncated": sum(s["truncated"] for s in scored),
            "completion_rate": run_n / n if n else float("nan"),
            "accuracy_primary": k / n if n else float("nan"),
            "correct_primary": k,
            "wilson95": stats.wilson_ci(k, n),
            "bootstrap95": stats.bootstrap_ci(prim, seed=seed) if n else None,
            "parseability": {
                kk: sum(s["parses"][kk]["status"] == "parsed" for s in scored) / n
                for kk in ("strict", "conservative", "exploratory")
            },
            "accuracy_by_parser": {
                kk: sum(s[f"correct_{kk}"] for s in scored) / n
                for kk in ("strict", "conservative", "exploratory")
            },
            "accuracy_primary_incl_truncated": sum(
                s.get(f"correct_{plan['primary_parser']}_incl_truncated", 0) for s in scored
            )
            / n,
            "accuracy_complete_case": (
                sum(s[f"correct_{plan['primary_parser']}"] for s in scored if s["status"] == "ok") / run_n
            )
            if run_n
            else None,
            "latency_s": {
                "median": statistics.median(lat),
                "p90": sorted(lat)[int(round(0.9 * (len(lat) - 1)))],
                "mean": statistics.fmean(lat),
                "total": sum(lat),
            }
            if lat
            else None,
            "completion_tokens": {"mean": statistics.fmean(toks), "total": sum(toks)} if toks else None,
            "retried_items": sum(s["n_attempts"] > 1 for s in scored),
        }
        if bench == "pubmedqa":
            summary["class_metrics"] = stats.class_metrics(
                [s["gold"] for s in scored],
                [None if s["truncated"] else s["parses"][plan["primary_parser"]]["label"] for s in scored],
                labels,
            )
        per_profile[p] = summary
        vectors[p] = prim
    comps, pvals = {}, {}
    for a, b in plan["comparison_family"]:
        if a in vectors and b in vectors:
            key = f"{a} vs {b}"
            mc = stats.mcnemar_exact(vectors[a], vectors[b])
            pb = stats.paired_bootstrap_diff(vectors[a], vectors[b], seed=seed)
            comps[key] = {"mcnemar": mc, "paired_bootstrap": pb}
            pvals[key] = mc["p"]
    if pvals:
        for key, h in stats.holm(pvals).items():
            comps[key]["holm"] = h
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "experiment_id": manifest["experiment_id"],
        "benchmark": bench,
        "per_profile": per_profile,
        "comparisons": comps,
        "item_rows": rows,
    }
