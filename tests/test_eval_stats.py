import math
import unittest

from pravida_eval import stats


class StatsTests(unittest.TestCase):
    def test_wilson_known(self):
        lo, hi = stats.wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 0.40383, places=4)
        self.assertAlmostEqual(hi, 0.59617, places=4)
        lo, hi = stats.wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.27753, places=4)

    def test_mcnemar_exact(self):
        r = stats.mcnemar_exact([1] * 5 + [0] * 10, [0] * 15)
        self.assertEqual((r["a_only"], r["b_only"]), (5, 0))
        self.assertAlmostEqual(r["p"], 0.0625, places=12)
        self.assertEqual(stats.mcnemar_exact([1, 0], [1, 0])["p"], 1.0)
        self.assertEqual(stats.mcnemar_exact([1, 1, 0], [0, 0, 1])["p"], 1.0)

    def test_bootstrap_deterministic_and_sane(self):
        v = [1] * 70 + [0] * 30
        a = stats.bootstrap_ci(v, B=2000, seed=7)
        self.assertEqual(a, stats.bootstrap_ci(v, B=2000, seed=7))
        self.assertTrue(a[0] < 0.7 < a[1])
        d = stats.paired_bootstrap_diff(v, v, B=500, seed=1)
        self.assertEqual(d["diff"], 0)
        self.assertEqual(d["ci"], (0.0, 0.0))

    def test_holm(self):
        h = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertTrue(h["a"]["reject"])
        self.assertFalse(h["b"]["reject"] or h["c"]["reject"])
        self.assertAlmostEqual(h["a"]["p_holm"], 0.03, places=12)
        self.assertAlmostEqual(h["c"]["p_holm"], 0.06, places=12)
        self.assertAlmostEqual(h["b"]["p_holm"], 0.06, places=12)

    def test_class_metrics_hand_computed(self):
        gold = ["yes", "yes", "no", "no", "maybe", "yes"]
        pred = ["yes", "no", "no", None, "maybe", "yes"]
        m = stats.class_metrics(gold, pred, ["yes", "no", "maybe"])
        self.assertEqual(m["confusion"]["no"]["__none__"], 1)
        self.assertAlmostEqual(m["per_class"]["yes"]["sensitivity"], 2 / 3, places=12)
        self.assertEqual(m["per_class"]["no"]["sensitivity"], 0.5)
        self.assertEqual(m["per_class"]["no"]["precision"], 0.5)
        self.assertAlmostEqual(m["balanced_accuracy"], (2 / 3 + 0.5 + 1) / 3, places=12)
        f1_yes = 2 * 1 * (2 / 3) / (1 + 2 / 3)
        self.assertAlmostEqual(m["macro_f1"], (f1_yes + 0.5 + 1) / 3, places=12)
        self.assertFalse(math.isnan(m["macro_f1"]))


if __name__ == "__main__":
    unittest.main()
