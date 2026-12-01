"""Committed evaluation-framework records: IDs and hashes only, consistent with each other."""

import json
import os
import unittest
from pathlib import Path

from pravida_eval.experiments import build_cohorts
from pravida_eval.hashing import sha256_file
from pravida_eval.prompts import load_profiles, load_template
from pravida_eval.registry import Registry, comparable, protocol_fingerprint, validate_entry

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    "18A": ROOT / "benchmarks/medqa/exp18A_medqa_cohorts.json",
    "18B": ROOT / "benchmarks/pubmedqa/exp18B_pubmedqa_cohorts.json",
}
BASE = {
    "model_id": "lingsante",
    "entry_version": 1,
    "upstream_id": "UNKNOWN",
    "revision": "UNKNOWN",
    "parameter_count": "UNKNOWN",
    "active_parameter_count": "UNKNOWN",
    "quantization": "UNKNOWN",
    "artifact_hashes": {},
    "license": "UNKNOWN",
    "hardware_platform": "Apple M5 Ultra Mac Studio 512GB",
    "inference_backend": "UNKNOWN",
}


class RegistryTests(unittest.TestCase):
    def test_registry_file_valid(self):
        reg = json.loads((ROOT / "registry/models.json").read_text())
        for e in reg["entries"]:
            self.assertEqual(validate_entry(e), [])

    def test_registry_append_only(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            r = Registry(Path(td) / "models.json")
            r.add(dict(BASE))
            with self.assertRaises(ValueError):
                r.add(dict(BASE))
            r.add(dict(BASE, entry_version=2))
            r.save()
            self.assertEqual(Registry(Path(td) / "models.json").latest("lingsante")["entry_version"], 2)
        self.assertTrue(validate_entry({"model_id": "x"}))

    def test_protocol_comparability(self):
        m = {
            "benchmark": "medqa",
            "variant": "v",
            "split": "test",
            "cohort": {"ids_sha256": "a"},
            "items_file_sha256": "i",
            "answers_file_sha256": "j",
            "template": {"sha256": "t"},
            "profiles": {},
            "decoding": {},
            "parser": {},
            "stats_plan": {},
            "option_order": "official",
            "model": {"x": 1},
        }
        fa = protocol_fingerprint(m)
        fb = protocol_fingerprint(dict(m, model={"x": 2}))
        fc = protocol_fingerprint(dict(m, template={"sha256": "t2"}))
        self.assertEqual(fa, fb)
        self.assertNotEqual(fa, fc)
        self.assertTrue(
            comparable(
                {"protocol_fingerprint": fa, "profile": "P1"}, {"protocol_fingerprint": fb, "profile": "P1"}
            )
        )
        self.assertFalse(
            comparable(
                {"protocol_fingerprint": fa, "profile": "P1"}, {"protocol_fingerprint": fc, "profile": "P1"}
            )
        )


class CommittedRecordTests(unittest.TestCase):
    def test_cohorts_disjoint_and_sized(self):
        for exp, f in COHORTS.items():
            with self.subTest(exp=exp):
                c = json.loads(f.read_text())
                self.assertEqual((len(c["dev"]["ids"]), len(c["test"]["ids"])), (20, 200))
                self.assertFalse(set(c["dev"]["ids"]) & set(c["test"]["ids"]))
                self.assertNotEqual(c["dev"]["split"], c["test"]["split"])

    def test_pubmedqa_test_cohort_within_official_ids(self):
        official = set((ROOT / "benchmarks/pubmedqa/pubmedqa_official_test_pmids.txt").read_text().split())
        self.assertEqual(len(official), 500)
        c = json.loads(COHORTS["18B"].read_text())
        self.assertLessEqual({i.removeprefix("pubmedqa-") for i in c["test"]["ids"]}, official)
        self.assertFalse({i.removeprefix("pubmedqa-") for i in c["dev"]["ids"]} & official)

    def test_protocol_drafts_match_committed_files(self):
        for exp, bench in (("18A", "medqa"), ("18B", "pubmedqa")):
            with self.subTest(exp=exp):
                p = json.loads((ROOT / f"benchmarks/{bench}/EXP{exp}_protocol_v1_draft.json").read_text())
                self.assertEqual(p["profiles"]["file"], "profiles_v2.json")
                self.assertEqual(p["decoding"]["seed"], 42)
                c = json.loads(COHORTS[exp].read_text())
                self.assertEqual(p["cohorts"]["test"]["ids_sha256"], c["test"]["ids_sha256"])
                self.assertEqual(p["cohorts"]["dev"]["ids_sha256"], c["dev"]["ids_sha256"])
                self.assertEqual(p["profiles"]["sha256"], load_profiles()["_sha256"])
                self.assertEqual(p["template"]["sha256"], load_template(bench)["_sha256"])

    def test_no_benchmark_text_committed(self):
        dirs = [ROOT / "benchmarks/medqa", ROOT / "benchmarks/pubmedqa", ROOT / "benchmarks/datasets"]
        for d in dirs:
            for f in d.glob("*.json*"):
                t = f.read_text()
                for marker in (
                    "Which of the following",
                    'LONG_ANSWER":',
                    '"question":',
                    '"answer_idx"',
                    '"final_decision":',
                    '"CONTEXTS"',
                ):
                    self.assertNotIn(marker, t, f"{f}: {marker}")


@unittest.skipUnless(
    os.environ.get("PRAVIDA_BENCHMARK_DIR"), "PRAVIDA_BENCHMARK_DIR not set (real data absent)"
)
class RealDataTests(unittest.TestCase):
    def test_normalized_hashes(self):
        bdir = Path(os.environ["PRAVIDA_BENCHMARK_DIR"])
        m = json.loads((ROOT / "benchmarks/datasets/data_manifest.json").read_text())
        for f, meta in m["normalized"].items():
            self.assertEqual(sha256_file(bdir / "normalized" / f), meta["sha256"], f)

    def test_frozen_cohorts_rebuild(self):
        bdir = Path(os.environ["PRAVIDA_BENCHMARK_DIR"])
        for exp, f in COHORTS.items():
            with self.subTest(exp=exp):
                frozen = json.loads(f.read_text())
                c = build_cohorts(bdir, exp)
                self.assertEqual(c["dev"]["ids_sha256"], frozen["dev"]["ids_sha256"])
                self.assertEqual(c["test"]["ids_sha256"], frozen["test"]["ids_sha256"])


if __name__ == "__main__":
    unittest.main()
