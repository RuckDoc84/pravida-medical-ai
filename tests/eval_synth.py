"""Synthetic raw benchmark files in the official layouts for evaluation-framework tests.

Contains no real benchmark content: every question, option and conclusion is generated here.
"""

import json
import tempfile
from pathlib import Path

from pravida_eval.datasets.convert import convert_medqa, convert_pubmedqa

LETTERS = "ABCD"


def make_raw(root: Path):
    us = root / "data_clean/questions/US"
    (us / "4_options").mkdir(parents=True)
    for split, n in [("train", 12), ("dev", 30), ("test", 40)]:
        p4 = us / f"4_options/phrases_no_exclude_{split}.jsonl"
        p5 = us / f"{split}.jsonl"
        with open(p4, "w") as f4, open(p5, "w") as f5:
            for i in range(n):
                opts = {L: f"synthetic option {L} {split} {i}" for L in LETTERS}
                ans = LETTERS[(i * 7) % 4]
                q = f"Synthetic {split} question {i}: which option is {{placeholder}} {{{{instruction}}}}?"
                meta = "step1" if i % 2 else "step2&3"
                rec = {
                    "question": q,
                    "answer": opts[ans],
                    "options": opts,
                    "meta_info": meta,
                    "answer_idx": ans,
                    "metamap_phrases": [],
                }
                f4.write(json.dumps(rec) + "\n")
                o5 = dict(opts, E="synthetic option E")
                rec5 = {
                    "question": q,
                    "answer": opts[ans],
                    "options": o5,
                    "meta_info": meta,
                    "answer_idx": ans,
                }
                f5.write(json.dumps(rec5) + "\n")
    data = root / "pubmedqa_data"
    data.mkdir()
    ori, gt = {}, {}
    labs = ["yes", "no", "maybe"]
    for i in range(60):
        pmid = str(1000 + i)
        lab = labs[0] if i % 5 < 3 else labs[1] if i % 5 == 3 else labs[2]
        ori[pmid] = {
            "QUESTION": f"Does synthetic factor {i} matter?",
            "CONTEXTS": [f"Background {i}.", f"Results {i}."],
            "LABELS": ["BACKGROUND", "RESULTS"],
            "MESHES": ["Synthetic"],
            "YEAR": "2020",
            "reasoning_required_pred": lab,
            "reasoning_free_pred": lab,
            "final_decision": lab,
            "LONG_ANSWER": f"SECRET CONCLUSION {i}: synthetic factor {i} matters ({lab}).",
        }
        if i % 2 == 0:
            gt[pmid] = lab
    (data / "ori_pqal.json").write_text(json.dumps(ori))
    (data / "test_ground_truth.json").write_text(json.dumps(gt))
    return us, data, ori


class SynthMixin:
    """unittest mixin: self.synth = {bdir, us, pubmed, ori, tmp} built in a fresh temp dir per test."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        tmp = Path(self._td.name)
        us, data, ori = make_raw(tmp / "raw")
        bdir = tmp / "bench"
        convert_medqa(us, bdir / "normalized")
        convert_pubmedqa(data, bdir / "normalized")
        self.synth = {"bdir": bdir, "us": us, "pubmed": data, "ori": ori, "tmp": tmp}

    def tearDown(self):
        self._td.cleanup()
