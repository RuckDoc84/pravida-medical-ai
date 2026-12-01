"""Frozen experiment manifests. A manifest pins every input that can change a score; its sha256 (over the
canonical JSON without the 'manifest_sha256' field) is the run identity. Runs refuse to resume under a
different manifest hash."""

from __future__ import annotations

import json
from pathlib import Path

from . import parsing
from .hashing import sha256_file, sha256_obj
from .io import write_json
from .prompts import load_profiles, load_template

STATS_PLAN = {
    "primary_parser": "conservative",
    "sensitivity_parsers": ["strict", "exploratory"],
    "primary_metric": "accuracy over ALL cohort items (intention-to-treat: missing, truncated, unparseable = incorrect)",
    "truncation_policy": "finish_reason=='length' -> scored incorrect in primary analysis regardless of content; parsed value retained for sensitivity analysis",
    "malformed_policy": "status in {empty,no_match,ambiguous} -> incorrect in primary; counted in parseability",
    "retry_policy": "retry only TransportError (connection/timeout, gateway 429 rate limit), max 2 retries, backoff 5s then 30s; if still failing, STOP the run without recording the item (resume later). Gateway busy/quota/auth/503/504 stop immediately. Never retry a completed HTTP 200 reply",
    "missing_data_policy": "only non-retryable per-item rejections (gateway 502) are recorded 'missing' = incorrect in primary; complete-case accuracy reported as sensitivity",
    "ci_single": "Wilson 95% (z=1.959963984540054) and percentile bootstrap 95% (B=10000, seeded)",
    "paired_tests": "exact two-sided McNemar on discordant pairs; paired bootstrap 95% CI of accuracy difference (B=10000, seeded)",
    "multiplicity": "Holm-Bonferroni within each benchmark over the prespecified comparison family (alpha=0.05)",
    "comparison_family": [
        ["P2_controlled_reasoning_256", "P1_native_nonthinking"],
        ["P3_controlled_reasoning_1024", "P1_native_nonthinking"],
        ["P4_native_thinking", "P1_native_nonthinking"],
        ["P2_controlled_reasoning_256", "C2_native_thinking_matched_289"],
        ["P3_controlled_reasoning_1024", "C3_native_thinking_matched_1057"],
    ],
    "pubmedqa_extra": ["macro_f1", "balanced_accuracy", "confusion_matrix", "per_class_sensitivity"],
    "bootstrap_seed": 20261129,
}


def build_manifest(
    *,
    experiment_id: str,
    benchmark: str,
    variant: str,
    split: str,
    cohort: dict,
    items_file: Path,
    answers_file: Path,
    profiles: list[str],
    decoding: dict,
    model_ref: dict,
    backend_desc: dict,
    data_manifest_sha256: str | None,
    purpose: str,
) -> dict:
    tpl = load_template(benchmark)
    prof = load_profiles()
    m = {
        "manifest_schema": "1.0",
        "experiment_id": experiment_id,
        "purpose": purpose,
        "benchmark": benchmark,
        "variant": variant,
        "split": split,
        "cohort": {
            "ids": cohort["ids"],
            "ids_sha256": cohort["ids_sha256"],
            "seed": cohort["seed"],
            "n": len(cohort["ids"]),
        },
        "items_file_sha256": sha256_file(items_file),
        "answers_file_sha256": sha256_file(answers_file),
        "data_manifest_sha256": data_manifest_sha256,
        "template": {
            "file": tpl["_file"],
            "id": tpl["template_id"],
            "version": tpl["version"],
            "sha256": tpl["_sha256"],
        },
        "profiles_file_sha256": prof["_sha256"],
        "profiles": {p: prof["profiles"][p] for p in profiles},
        "decoding": decoding,
        "parser": {"version": parsing.PARSER_VERSION, "source_sha256": sha256_file(parsing.__file__)},
        "option_order": "official (source) order; randomized order is a separate experiment",
        "stats_plan": STATS_PLAN,
        "model": model_ref,
        "backend": backend_desc,
        "execution": {
            "concurrency": 1,
            "profile_order": list(profiles),
            "order": "profile-major (profile_order), then cohort order",
        },
    }
    m["manifest_sha256"] = sha256_obj(m)
    return m


def verify_manifest(m: dict) -> bool:
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    return sha256_obj(body) == m.get("manifest_sha256")


def freeze(m: dict, path: Path) -> None:
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("manifest_sha256") != m["manifest_sha256"]:
            raise FileExistsError(
                f"{path} already frozen with a different hash; create a new version instead"
            )
        return
    write_json(path, m)
