#!/usr/bin/env python3
"""Phase 1: verify raw downloads, convert to normalized schema, write data_manifest.json.

Expected raw layout (produced by benchmarks/datasets/fetch_raw.sh):
  raw/gdrive_medqa/medqa_data.zip + extracted data_clean/questions/US/...
  raw/gh_pubmedqa/ (git clone), raw/gh_medqa/ (git clone)
  raw/hf/GBaker__MedQA-USMLE-4-options, raw/hf/bigbio__med_qa, raw/hf/qiaojin__PubMedQA (pinned snapshots)
Only parses data files. Never imports or runs code from the downloaded repos.
"""

from __future__ import annotations

import argparse
import collections
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pravida_eval.datasets.convert import CONVERTER_VERSION, convert_medqa, convert_pubmedqa  # noqa: E402
from pravida_eval.hashing import sha256_file, sha256_obj  # noqa: E402
from pravida_eval.io import read_jsonl, write_json  # noqa: E402

PUBLISHED = {
    "medqa_us_4opt": {"train": 10178, "dev": 1272, "test": 1273},
    "medqa_us_5opt": {"train": 10178, "dev": 1272, "test": 1273},
    "pubmedqa_pqal": {"total": 1000, "test": 500},
}


def git_head(path: Path) -> dict:
    def g(*a):
        return subprocess.check_output(["git", "-C", str(path), *a], text=True).strip()

    return {
        "commit": g("rev-parse", "HEAD"),
        "commit_date": g("log", "-1", "--format=%cI"),
        "remote": g("remote", "get-url", "origin"),
    }


def file_entries(root: Path, rels: list[str]) -> list[dict]:
    return [{"path": r, "sha256": sha256_file(root / r), "bytes": (root / r).stat().st_size} for r in rels]


def dup_count(values):
    c = collections.Counter(values)
    return sum(n - 1 for n in c.values() if n > 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    args = ap.parse_args()
    raw, bdir = Path(args.raw_dir), Path(args.benchmark_dir)
    us = raw / "gdrive_medqa/data_clean/questions/US"
    norm = bdir / "normalized"

    m: dict = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": {
            "script": "benchmarks/datasets/acquire_and_verify.py",
            "script_sha256": sha256_file(__file__),
            "converter_version": CONVERTER_VERSION,
            "converter_sha256": sha256_file(
                Path(__file__).resolve().parents[2] / "pravida_eval/datasets/convert.py"
            ),
            "python": platform.python_version(),
        },
        "sources": {},
        "checks": {},
        "normalized": {},
    }

    # ---------- sources ----------
    medqa_rels = [
        f"data_clean/questions/US/{p}"
        for p in [
            "4_options/phrases_no_exclude_train.jsonl",
            "4_options/phrases_no_exclude_dev.jsonl",
            "4_options/phrases_no_exclude_test.jsonl",
            "train.jsonl",
            "dev.jsonl",
            "test.jsonl",
            "US_qbank.jsonl",
        ]
    ]
    m["sources"]["medqa_original"] = {
        "url": "https://drive.google.com/file/d/1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw/view (linked from https://github.com/jind11/MedQA README)",
        "archive": {
            "file": "medqa_data.zip",
            "sha256": sha256_file(raw / "gdrive_medqa/medqa_data.zip"),
            "bytes": (raw / "gdrive_medqa/medqa_data.zip").stat().st_size,
        },
        "files": file_entries(raw / "gdrive_medqa", medqa_rels),
        "github_repo": git_head(raw / "gh_medqa"),
        "license": "MIT (LICENSE file in jind11/MedQA repo, 'Copyright (c) 2022 Di Jin'); underlying questions derived from USMLE-style question banks - see DATASETS.md caveat",
    }
    gb = raw / "hf" / "GBaker__MedQA-USMLE-4-options"
    m["sources"]["medqa_hf_gbaker"] = {
        "url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options",
        "revision": "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18",
        "files": file_entries(
            gb, ["phrases_no_exclude_train.jsonl", "phrases_no_exclude_test.jsonl", "README.md"]
        ),
        "license": "cc-by-4.0 (dataset card metadata)",
        "note": "No dev split in this repo.",
    }
    bb = raw / "hf/bigbio__med_qa"
    bb_rels = sorted(str(p.relative_to(bb)) for p in bb.glob("med_qa_en_*/*.parquet"))
    m["sources"]["medqa_hf_bigbio"] = {
        "url": "https://huggingface.co/datasets/bigbio/med_qa",
        "revision": "484a6c066fe8e75c83edea0c88b5169316714fcd",
        "files": file_entries(bb, bb_rels),
        "license": "unknown (dataset card: license: unknown, bigbio_license_shortname: UNKNOWN)",
    }
    gp = raw / "gh_pubmedqa"
    m["sources"]["pubmedqa_original"] = {
        "url": "https://github.com/pubmedqa/pubmedqa",
        "github_repo": git_head(gp),
        "files": file_entries(
            gp,
            [
                "data/ori_pqal.json",
                "data/test_ground_truth.json",
                "preprocess/split_dataset.py",
                "evaluation.py",
                "LICENSE",
            ],
        ),
        "license": "MIT (LICENSE file, 'Copyright (c) 2019 pubmedqa')",
    }
    hp = raw / "hf/qiaojin__PubMedQA"
    hp_rels = sorted(str(p.relative_to(hp)) for p in hp.glob("*/*.parquet")) + ["README.md"]
    m["sources"]["pubmedqa_hf"] = {
        "url": "https://huggingface.co/datasets/qiaojin/PubMedQA",
        "revision": "9001f2853fb87cab8d220904e0de81ac6973b318",
        "files": file_entries(hp, hp_rels),
        "license": "mit (dataset card metadata)",
    }

    # ---------- MedQA checks ----------
    mc = {}
    for variant, pat in [
        ("medqa_us_4opt", "4_options/phrases_no_exclude_{}.jsonl"),
        ("medqa_us_5opt", "{}.jsonl"),
    ]:
        v = {}
        qsets = {}
        for split in ["train", "dev", "test"]:
            rows = list(read_jsonl(us / pat.format(split)))
            qsets[split] = [r["question"].strip() for r in rows]
            v[split] = {
                "rows": len(rows),
                "published": PUBLISHED[variant][split],
                "match": len(rows) == PUBLISHED[variant][split],
                "label_distribution": dict(
                    sorted(collections.Counter(r["answer_idx"] for r in rows).items())
                ),
                "meta_info_distribution": dict(
                    sorted(collections.Counter(r.get("meta_info") for r in rows).items())
                ),
                "option_counts": sorted(set(len(r["options"]) for r in rows)),
                "answer_text_mismatch": sum(r["options"][r["answer_idx"]] != r["answer"] for r in rows),
                "duplicate_question_texts_within_split": dup_count(qsets[split]),
                "options_with_trailing_whitespace_or_quote": sum(
                    1
                    for r in rows
                    for o in r["options"].values()
                    if o != o.strip() or o.rstrip().endswith('"')
                ),
                "questions_referring_to_absent_summary": sum(
                    "refer to the summary above" in r["question"].lower() for r in rows
                ),
            }
        v["cross_split_exact_question_overlap"] = {
            "train_test": len(set(qsets["train"]) & set(qsets["test"])),
            "dev_test": len(set(qsets["dev"]) & set(qsets["test"])),
            "train_dev": len(set(qsets["train"]) & set(qsets["dev"])),
        }
        mc[variant] = v
    # 4opt vs 5opt alignment
    align = {}
    for split in ["train", "dev", "test"]:
        a = list(read_jsonl(us / f"4_options/phrases_no_exclude_{split}.jsonl"))
        b = list(read_jsonl(us / f"{split}.jsonl"))
        align[split] = {
            "same_question_by_line": sum(
                x["question"] == y["question"] for x, y in zip(a, b, strict=False)
            ),
            "same_answer_text_by_line": sum(x["answer"] == y["answer"] for x, y in zip(a, b, strict=False)),
            "rows": len(a),
        }
    mc["alignment_4opt_vs_5opt"] = align
    mc["US_qbank_rows"] = sum(1 for _ in open(us / "US_qbank.jsonl", encoding="utf-8"))
    # HF byte-identity
    mc["gbaker_byte_identical_to_original"] = {
        s: sha256_file(gb / f"phrases_no_exclude_{s}.jsonl")
        == sha256_file(us / f"4_options/phrases_no_exclude_{s}.jsonl")
        for s in ["train", "test"]
    }
    try:
        import pyarrow.parquet as pq

        def bigbio_rows(cfg, split):
            t = pq.read_table(next((bb / cfg).glob(f"{split}-*.parquet"))).to_pylist()
            return [
                (r["question"], tuple((o["key"], o["value"]) for o in r["options"]), r["answer_idx"])
                for r in t
            ]

        def orig_rows(rel):
            return [
                (r["question"], tuple(sorted(r["options"].items())), r["answer_idx"])
                for r in read_jsonl(us / rel)
            ]

        eq = {}
        for cfg, pat in [
            ("med_qa_en_4options_source", "4_options/phrases_no_exclude_{}.jsonl"),
            ("med_qa_en_source", "{}.jsonl"),
        ]:
            for split, bsplit in [("train", "train"), ("dev", "validation"), ("test", "test")]:
                eq[f"{cfg}.{bsplit}"] = bigbio_rows(cfg, bsplit) == orig_rows(pat.format(split))
        mc["bigbio_source_configs_equal_original_in_order"] = eq
    except ImportError:
        mc["bigbio_source_configs_equal_original_in_order"] = "skipped (pyarrow unavailable)"
    m["checks"]["medqa"] = mc

    # ---------- PubMedQA checks ----------
    ori = json.loads((gp / "data/ori_pqal.json").read_text(encoding="utf-8"))
    gt = json.loads((gp / "data/test_ground_truth.json").read_text(encoding="utf-8"))
    pc = {
        "pqal_rows": len(ori),
        "pqal_published": 1000,
        "pqal_label_distribution": dict(
            sorted(collections.Counter(v["final_decision"] for v in ori.values()).items())
        ),
        "official_test_rows": len(gt),
        "official_test_published": 500,
        "official_test_label_distribution": dict(sorted(collections.Counter(gt.values()).items())),
        "official_test_ids_subset_of_pqal": set(gt) <= set(ori),
        "official_test_label_mismatch_vs_pqal": sum(ori[p]["final_decision"] != gt[p] for p in gt),
        "cv_pool_rows": len(set(ori) - set(gt)),
        "cv_pool_label_distribution": dict(
            sorted(collections.Counter(ori[p]["final_decision"] for p in ori if p not in gt).items())
        ),
        "duplicate_question_texts": dup_count(v["QUESTION"].strip().lower() for v in ori.values()),
        "duplicate_pmids": len(ori) - len(set(ori)),
        "official_test_pmids_sorted_sha256": sha256_obj(sorted(gt, key=int)),
        "official_test_id_source": "data/test_ground_truth.json in pubmedqa/pubmedqa (keys = PMIDs); corresponds to the 500-item test half produced by preprocess/split_dataset.py (random.seed(0)); NOT re-generated here",
    }
    try:
        import pyarrow.parquet as pq

        t = pq.read_table(next((hp / "pqa_labeled").glob("*.parquet"))).to_pylist()
        diffs = 0
        for r in t:
            o = ori[str(r["pubid"])]
            if (
                o["QUESTION"] != r["question"]
                or o["final_decision"] != r["final_decision"]
                or o["LONG_ANSWER"] != r["long_answer"]
                or list(o["CONTEXTS"]) != list(r["context"]["contexts"])
            ):
                diffs += 1
        pc["hf_pqa_labeled"] = {
            "rows": len(t),
            "same_pmid_set_as_github": set(str(r["pubid"]) for r in t) == set(ori),
            "content_diffs_vs_github": diffs,
            "split_note": "HF exposes PQA-L as a single 'train' split of 1000; the official 500 test IDs must be applied from test_ground_truth.json",
        }
        pa = pq.read_table(
            next((hp / "pqa_artificial").glob("*.parquet")), columns=["pubid", "final_decision"]
        ).to_pylist()
        pu = pq.read_table(next((hp / "pqa_unlabeled").glob("*.parquet")), columns=["pubid"]).to_pylist()
        pa_ids = {str(r["pubid"]) for r in pa}
        pu_ids = {str(r["pubid"]) for r in pu}
        pc["hf_pqa_artificial"] = {
            "rows": len(pa),
            "label_distribution": dict(
                sorted(collections.Counter(r["final_decision"] for r in pa).items())
            ),
            "overlap_with_pqal": len(pa_ids & set(ori)),
            "overlap_with_official_test": len(pa_ids & set(gt)),
        }
        pc["hf_pqa_unlabeled"] = {
            "rows": len(pu),
            "overlap_with_pqal": len(pu_ids & set(ori)),
            "overlap_with_official_test": len(pu_ids & set(gt)),
        }
    except ImportError:
        pc["hf_cross_check"] = "skipped (pyarrow unavailable)"
    m["checks"]["pubmedqa"] = pc

    # ---------- convert ----------
    stats = convert_medqa(us, norm)
    stats.update(convert_pubmedqa(gp / "data", norm))
    for f in sorted(norm.glob("*.jsonl")):
        m["normalized"][f.name] = {
            "sha256": sha256_file(f),
            "rows": sum(1 for _ in open(f, encoding="utf-8")),
        }
    m["normalized_location"] = (
        "<benchmark_dir>/normalized/ (benchmark_dir is configuration; content NOT committed to git)"
    )
    write_json(args.manifest_out, m)
    print(json.dumps({"rows": stats}, indent=1))


if __name__ == "__main__":
    main()
