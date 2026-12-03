"""Experiment 18A (MedQA) / 18B (PubMedQA) definitions and deterministic cohort construction."""

from __future__ import annotations

from pathlib import Path

from .cohorts import select
from .datasets.loader import BENCHMARKS, load_answers, load_items

EXPERIMENTS = {
    "18A": {
        "benchmark": "medqa",
        "variant": "medqa_us_4opt",
        "dev_split": "dev",
        "test_split": "test",
        "stratify": "meta_info",
        "seed_dev": "pravida-exp18A-medqa-dev-v1",
        "seed_test": "pravida-exp18A-medqa-test-v1",
    },
    "18B": {
        "benchmark": "pubmedqa",
        "variant": "pubmedqa_pqal",
        "dev_split": "cv_pool",
        "test_split": "test",
        "stratify": "gold_label",
        "seed_dev": "pravida-exp18B-pubmedqa-dev-v1",
        "seed_test": "pravida-exp18B-pubmedqa-test-v1",
    },
}
N_DEV, N_TEST = 20, 200
DEFAULT_PROFILES = [
    "P1_native_nonthinking",
    "P2_controlled_reasoning_256",
    "P3_controlled_reasoning_1024",
    "P4_native_thinking",
    "C2_native_thinking_matched_289",
    "C3_native_thinking_matched_1057",
]
DECODING = {"temperature": 0.0, "top_p": 1.0, "seed": 42}  # gateway-enforced (benchmark_gateway_v02.py:190)


def build_cohorts(bdir: Path, exp: str) -> dict:
    e = EXPERIMENTS[exp]
    out = {
        "experiment": exp,
        "benchmark": e["benchmark"],
        "variant": e["variant"],
        "stratify": e["stratify"],
        "selection_method": "proportional stratified; largest-remainder allocation; within-stratum rank sha256(seed\\x1fid); ids output in official order",
    }
    for kind in ("dev", "test"):
        split = e[f"{kind}_split"]
        items = load_items(bdir, e["variant"], split)
        if e["stratify"] == "meta_info":
            strata = [(it["id"], it["meta"]["meta_info"]) for it in items]
        else:
            # stratifying on the gold label uses labels for SELECTION only; they never reach the runner
            ans = load_answers(bdir, e["variant"], split)
            strata = [(it["id"], ans[it["id"]]) for it in items]
        sel = select(strata, N_DEV if kind == "dev" else N_TEST, e[f"seed_{kind}"])
        sel["split"] = split
        out[kind] = sel
    return out


def labels(exp: str):
    return BENCHMARKS[EXPERIMENTS[exp]["benchmark"]]["labels"]
