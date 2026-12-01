#!/usr/bin/env python3
"""Emit protocol drafts (EXP18A/18B) pinning cohorts, template, profiles, parser and stats plan by hash."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pravida_eval import parsing  # noqa: E402
from pravida_eval.experiments import DECODING, DEFAULT_PROFILES, EXPERIMENTS  # noqa: E402
from pravida_eval.hashing import sha256_file, sha256_obj  # noqa: E402
from pravida_eval.io import write_json  # noqa: E402
from pravida_eval.manifest import STATS_PLAN  # noqa: E402
from pravida_eval.prompts import load_profiles, load_template  # noqa: E402

dm = json.loads((ROOT / "benchmarks/datasets/data_manifest.json").read_text())
for exp, e in EXPERIMENTS.items():
    bench_dir = ROOT / "benchmarks" / e["benchmark"]
    coh = json.loads((bench_dir / f"exp{exp}_{e['benchmark']}_cohorts.json").read_text())
    t = load_template(e["benchmark"])
    p = {
        "protocol_id": f"EXP{exp}-{e['benchmark'].upper()}-PROTOCOL",
        "protocol_version": "1.0.0-draft",
        "status": "DRAFT - freeze only after (1) dev-pilot prompt/scoring validation on the Mac Studio through the v0.2 gateway, (2) owner decisions listed in open_owner_decisions, (3) owner sign-off",
        "benchmark": e["benchmark"],
        "variant": e["variant"],
        "data": {
            f"{e['variant']}.{s}.{k}.jsonl": dm["normalized"][f"{e['variant']}.{s}.{k}.jsonl"]
            for s in (e["dev_split"], e["test_split"])
            for k in ("items", "answers")
        },
        "cohorts": {
            k: {
                "split": coh[k]["split"],
                "n": coh[k]["n"],
                "seed": coh[k]["seed"],
                "ids_sha256": coh[k]["ids_sha256"],
                "allocation": coh[k]["allocation"],
            }
            for k in ("dev", "test")
        },
        "cohort_file": f"benchmarks/{e['benchmark']}/exp{exp}_{e['benchmark']}_cohorts.json",
        "template": {"file": t["_file"], "sha256": t["_sha256"], "version": t["version"], "shots": 0},
        "profiles": {
            "file": "profiles_v2.json",
            "sha256": load_profiles()["_sha256"],
            "names": DEFAULT_PROFILES,
        },
        "decoding": DECODING,
        "option_order": "official source order (principal comparison); randomized order = separate experiment",
        "parser": {"version": parsing.PARSER_VERSION, "sha256": sha256_file(parsing.__file__)},
        "stats_plan": STATS_PLAN,
        "execution_path": "benchmark_gateway_v02.py on 127.0.0.1:8081 (bearer file), profiles selected by alias",
        "resolved_from_repo": {
            "thinking_switch": "gateway alias -> chat_template_kwargs.enable_thinking (benchmark_gateway_v02.py:24-29,207-218)",
            "controller": "alias -> reasoning_budget; v0.3 logits processor forces </think> at budget "
            "(inference/reasoning_budget.py:43-63)",
            "cap_counts_reasoning": "yes: max_tokens bounds all generated tokens; gateway requires cap >= budget+33",
        },
        "verification_required": [
            "seed=42/temperature=0 determinism on the gateway: repeat 5 dev items twice and compare content hashes",
            "dev pilot: format compliance, truncation and 502 content-rejection rates per profile",
        ],
        "open_owner_decisions": [
            "P1 cap 32 (17A arm A used 8); P4 cap 4096 (17A arm D used 2048; gateway default max 4096)",
            "official option order here vs randomized order in 17A (docs/limitations.md:7)",
            "truncated outputs scored incorrect here (ITT); 17A counted a parsed answer correct regardless "
            "(normal_stop_correct was its sensitivity variant)",
            "gateway credential allocation must cover requests: 200 x 6 profiles = 1200 per benchmark plus dev pilot",
        ],
    }
    p["protocol_sha256"] = sha256_obj(p)
    write_json(bench_dir / f"EXP{exp}_protocol_v1_draft.json", p)
    print(exp, p["protocol_sha256"])
