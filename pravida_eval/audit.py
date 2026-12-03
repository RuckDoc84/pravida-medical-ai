"""Independent integrity audit (deterministic; does not trust the runner's own summaries)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import parsing
from .datasets.loader import FORBIDDEN_ITEM_KEYS
from .hashing import sha256_file, sha256_id_list, sha256_text
from .manifest import verify_manifest
from .prompts import prompt_fingerprint, render


def _check(results, name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})


def audit_data(benchmark_dir: Path, data_manifest: dict) -> list[dict]:
    res = []
    norm = Path(benchmark_dir) / "normalized"
    for fname, meta in data_manifest["normalized"].items():
        p = norm / fname
        _check(res, f"normalized_hash:{fname}", p.exists() and sha256_file(p) == meta["sha256"], "")
    return res


def audit_cohorts(
    dev_ids: list[str], test_ids: list[str], official_test_ids: set[str], frozen: dict
) -> list[dict]:
    res = []
    _check(res, "dev_test_disjoint", not (set(dev_ids) & set(test_ids)))
    _check(res, "dev_outside_official_test", not (set(dev_ids) & official_test_ids))
    _check(res, "test_cohort_within_official_test", set(test_ids) <= official_test_ids)
    _check(res, "test_cohort_no_duplicates", len(set(test_ids)) == len(test_ids))
    _check(res, "test_ids_hash_matches_frozen", sha256_id_list(test_ids) == frozen["test"]["ids_sha256"])
    _check(res, "dev_ids_hash_matches_frozen", sha256_id_list(dev_ids) == frozen["dev"]["ids_sha256"])
    return res


def audit_run(
    run_dir: Path,
    manifest: dict,
    items_by_id: dict,
    items_file: Path,
    answers_file: Path,
    long_answers: dict[str, str] | None = None,
) -> list[dict]:
    res = []
    run_dir = Path(run_dir)
    _check(res, "manifest_self_hash", verify_manifest(manifest))
    stored = json.loads((run_dir / "manifest.json").read_text())
    _check(res, "run_manifest_matches", stored.get("manifest_sha256") == manifest["manifest_sha256"])
    _check(res, "items_file_hash", sha256_file(items_file) == manifest["items_file_sha256"])
    _check(res, "answers_file_hash", sha256_file(answers_file) == manifest["answers_file_sha256"])
    _check(res, "parser_source_hash", sha256_file(parsing.__file__) == manifest["parser"]["source_sha256"])
    leaked = [i for i, it in items_by_id.items() if FORBIDDEN_ITEM_KEYS & set(it)]
    _check(res, "no_gold_fields_in_items", not leaked, f"{len(leaked)} items")
    recs = [
        json.loads(line) for line in open(run_dir / "responses.jsonl", encoding="utf-8") if line.strip()
    ]
    keys = Counter((r["profile"], r["item_id"]) for r in recs)
    dups = [k for k, c in keys.items() if c > 1]
    _check(res, "one_record_per_profile_item", not dups, f"{len(dups)} duplicates")
    _check(
        res,
        "records_single_manifest",
        all(r["manifest_sha256"] == manifest["manifest_sha256"] for r in recs),
    )
    cohort = set(manifest["cohort"]["ids"])
    _check(res, "records_within_cohort", all(r["item_id"] in cohort for r in recs))
    bad_prompt, bad_content, bad_item, leak = 0, 0, 0, 0
    for r in recs:
        it = items_by_id[r["item_id"]]
        msgs = render(it, manifest["profiles"][r["profile"]]["instruction"])
        if prompt_fingerprint(msgs) != r["prompt_sha256"]:
            bad_prompt += 1
        if it["content_sha256"] != r["item_content_sha256"]:
            bad_item += 1
        if (
            r.get("response")
            and r["response"].get("content") is not None
            and sha256_text(r["response"]["content"]) != r["content_sha256"]
        ):
            bad_content += 1
        if long_answers:
            la = long_answers.get(r["item_id"])
            text = "\n".join(m["content"] for m in msgs)
            if la and la.strip() and la.strip()[:200] in text:
                leak += 1
    _check(res, "prompts_reproduce_from_frozen_template", bad_prompt == 0, f"{bad_prompt} mismatches")
    _check(res, "item_content_unchanged", bad_item == 0, f"{bad_item} mismatches")
    _check(res, "response_content_hash", bad_content == 0, f"{bad_content} mismatches")
    if long_answers is not None:
        _check(
            res, "no_long_answer_in_prompts", leak == 0, f"{leak} prompts contain the abstract conclusion"
        )
    # official option order preserved: rendered option letters appear in A..D order
    if manifest["benchmark"] == "medqa":
        ok = all(list(it["options"]) == sorted(it["options"]) for it in items_by_id.values())
        _check(res, "official_option_order", ok)
    return res


def summarize(results: list[dict]) -> dict:
    return {
        "passed": all(r["ok"] for r in results),
        "n_checks": len(results),
        "failed": [r for r in results if not r["ok"]],
        "checks": results,
    }
