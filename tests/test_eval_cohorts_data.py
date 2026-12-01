import json
import tempfile
import unittest
from pathlib import Path

from eval_synth import SynthMixin

import pravida_eval.experiments as E
from pravida_eval.cohorts import allocate, select
from pravida_eval.datasets.convert import convert_medqa, convert_pubmedqa
from pravida_eval.datasets.loader import load_items
from pravida_eval.hashing import sha256_file
from pravida_eval.prompts import render


class CohortTests(unittest.TestCase):
    def test_allocate_sums(self):
        self.assertEqual(
            allocate({"yes": 276, "no": 169, "maybe": 55}, 200), {"yes": 110, "no": 68, "maybe": 22}
        )

    def test_select_deterministic_and_order(self):
        pool = [(f"id{i:03d}", "s1" if i % 3 else "s2") for i in range(100)]
        a = select(pool, 20, "seed-x")
        self.assertEqual(a, select(list(pool), 20, "seed-x"))
        self.assertNotEqual(a["ids"], select(pool, 20, "seed-y")["ids"])
        self.assertEqual(a["ids"], sorted(a["ids"]))
        d = select(pool, 20, "seed-x", exclude=set(a["ids"]))
        self.assertFalse(set(d["ids"]) & set(a["ids"]))


class SyntheticDataTests(SynthMixin, unittest.TestCase):
    def test_experiment_cohorts_isolated(self):
        old = (E.N_DEV, E.N_TEST)
        E.N_DEV, E.N_TEST = 5, 10
        try:
            for exp in ("18A", "18B"):
                with self.subTest(exp=exp):
                    c = E.build_cohorts(self.synth["bdir"], exp)
                    self.assertEqual((len(c["dev"]["ids"]), len(c["test"]["ids"])), (5, 10))
                    self.assertFalse(set(c["dev"]["ids"]) & set(c["test"]["ids"]))
                    self.assertNotEqual(c["dev"]["split"], c["test"]["split"])
        finally:
            E.N_DEV, E.N_TEST = old

    def test_conversion_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            out2 = Path(td)
            convert_medqa(self.synth["us"], out2)
            convert_pubmedqa(self.synth["pubmed"], out2)
            for f in sorted(out2.glob("*.jsonl")):
                self.assertEqual(
                    sha256_file(f), sha256_file(self.synth["bdir"] / "normalized" / f.name), f.name
                )

    def test_pubmedqa_split_uses_official_ids(self):
        gt = json.loads((self.synth["pubmed"] / "test_ground_truth.json").read_text())
        test = load_items(self.synth["bdir"], "pubmedqa_pqal", "test")
        pool = load_items(self.synth["bdir"], "pubmedqa_pqal", "cv_pool")
        self.assertEqual({i["source"]["pmid"] for i in test}, set(gt))
        self.assertFalse({i["id"] for i in test} & {i["id"] for i in pool})

    def test_no_gold_or_conclusion_in_items_or_prompts(self):
        for split in ("test", "cv_pool"):
            for it in load_items(self.synth["bdir"], "pubmedqa_pqal", split):
                blob = json.dumps(it)
                self.assertNotIn("SECRET CONCLUSION", blob)
                self.assertNotIn("final_decision", blob)
                for instr in ("answer_only", "reasoning"):
                    text = "".join(m["content"] for m in render(it, instr))
                    self.assertNotIn("SECRET CONCLUSION", text)

    def test_placeholder_injection_is_inert(self):
        it = load_items(self.synth["bdir"], "medqa_us_4opt", "dev")[0]
        msg = render(it, "answer_only")[0]["content"]
        self.assertIn("{{instruction}}", msg)
        self.assertEqual(msg.count("ANSWER: X"), 1)
        self.assertTrue(msg.index("A. ") < msg.index("B. ") < msg.index("C. ") < msg.index("D. "))


if __name__ == "__main__":
    unittest.main()
