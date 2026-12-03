"""End-to-end on synthetic data with the mock backend: freeze -> run (retries, interruption, resume)
-> score -> audit, plus tamper detection, fatal-stop handling and the owner-approval gate."""

import json
import unittest

from eval_synth import SynthMixin

from pravida_eval import audit, scoring
from pravida_eval.backends import FatalBackendError, MockBackend, NonRetryableFailure, TransportError
from pravida_eval.budget import ResourceBudget, estimate
from pravida_eval.cli import main as cli_main
from pravida_eval.cohorts import select
from pravida_eval.datasets.loader import load_answers, load_items
from pravida_eval.experiments import DECODING, DEFAULT_PROFILES
from pravida_eval.hashing import sha256_obj
from pravida_eval.manifest import build_manifest, verify_manifest
from pravida_eval.scheduler import run

NOSLEEP = {"sleep": lambda s: None}


class _FailingBackend(MockBackend):
    def __init__(self, exc, after=0):
        super().__init__()
        self.exc, self.after, self.n = exc, after, 0

    def generate(self, req):
        self.n += 1
        if self.n > self.after:
            raise self.exc
        return super().generate(req)


class PipelineTests(SynthMixin, unittest.TestCase):
    def _setup(self, bench="pubmedqa", n=12):
        variant, split = ("pubmedqa_pqal", "test") if bench == "pubmedqa" else ("medqa_us_4opt", "test")
        items = load_items(self.synth["bdir"], variant, split)
        coh = select([(i["id"], "all") for i in items], n, "t")
        norm = self.synth["bdir"] / "normalized"
        m = build_manifest(
            experiment_id="T",
            benchmark=bench,
            variant=variant,
            split=split,
            cohort=coh,
            items_file=norm / f"{variant}.{split}.items.jsonl",
            answers_file=norm / f"{variant}.{split}.answers.jsonl",
            profiles=DEFAULT_PROFILES[:2] + ["C2_native_thinking_matched_289"],
            decoding=DECODING,
            model_ref={"model_id": "mock"},
            backend_desc={"backend": "mock"},
            data_manifest_sha256=None,
            purpose="dev",
        )
        return m, items, variant, split

    def test_run_resume_score_audit(self):
        for bench in ("pubmedqa", "medqa"):
            with self.subTest(bench=bench):
                m, items, variant, split = self._setup(bench)
                self.assertTrue(verify_manifest(m))
                self.assertEqual(m["decoding"]["seed"], 42)
                rd = self.synth["tmp"] / f"run_{bench}"
                be = MockBackend(fail_first_n=1)
                r1 = run(m, items, be, rd, budget=ResourceBudget(max_requests=7), **NOSLEEP)
                self.assertEqual((r1["stop_reason"], r1["new_records"]), ("budget:max_requests", 7))
                r2 = run(m, items, be, rd, **NOSLEEP)
                self.assertEqual((r2["stop_reason"], r2["total_records"]), (None, 36))
                self.assertEqual(run(m, items, be, rd, **NOSLEEP)["new_records"], 0)
                recs = [json.loads(line) for line in open(rd / "responses.jsonl")]
                self.assertTrue(all(len(r["attempts"]) in (1, 2) for r in recs))
                self.assertTrue(any(len(r["attempts"]) == 2 for r in recs))
                self.assertTrue(all(r["attempts"][-1]["ok"] for r in recs))
                ans = load_answers(self.synth["bdir"], variant, split)
                byid = {i["id"]: i for i in items}
                res = scoring.score_run(rd, m, ans, byid)
                again = scoring.score_run(rd, m, ans, byid)
                self.assertEqual(json.dumps(res, sort_keys=True), json.dumps(again, sort_keys=True))
                for s in res["per_profile"].values():
                    self.assertEqual((s["n_cohort"], s["n_completed"]), (12, 12))
                    self.assertTrue(0 <= s["accuracy_primary"] <= 1)
                self.assertIn(
                    "P2_controlled_reasoning_256 vs C2_native_thinking_matched_289", res["comparisons"]
                )
                la = None
                if bench == "pubmedqa":
                    self.assertIn("macro_f1", res["per_profile"]["P1_native_nonthinking"]["class_metrics"])
                    la = {f"pubmedqa-{k}": v["LONG_ANSWER"] for k, v in self.synth["ori"].items()}
                norm = self.synth["bdir"] / "normalized"
                a = audit.summarize(
                    audit.audit_run(
                        rd,
                        m,
                        byid,
                        norm / f"{variant}.{split}.items.jsonl",
                        norm / f"{variant}.{split}.answers.jsonl",
                        la,
                    )
                )
                self.assertTrue(a["passed"], a["failed"])
                self.assertEqual(
                    estimate([r["response"]["latency_s"] for r in recs], 200, 6)["requests"], 1200
                )

    def test_audit_detects_tampering(self):
        m, items, variant, split = self._setup()
        rd = self.synth["tmp"] / "run_t"
        run(m, items, MockBackend(), rd, **NOSLEEP)
        lines = open(rd / "responses.jsonl").read().splitlines()
        rec = json.loads(lines[0])
        rec["response"]["content"] = "ANSWER: yes (edited)"
        lines[0] = json.dumps(rec)
        lines.append(lines[1])
        (rd / "responses.jsonl").write_text("\n".join(lines) + "\n")
        byid = {i["id"]: i for i in items}
        norm = self.synth["bdir"] / "normalized"
        a = audit.summarize(
            audit.audit_run(
                rd,
                m,
                byid,
                norm / f"{variant}.{split}.items.jsonl",
                norm / f"{variant}.{split}.answers.jsonl",
            )
        )
        failed = {f["check"] for f in a["failed"]}
        self.assertLessEqual({"response_content_hash", "one_record_per_profile_item"}, failed)

    def test_manifest_edit_rejected(self):
        m, items, *_ = self._setup()
        m["decoding"] = dict(m["decoding"], temperature=0.7)
        with self.assertRaises(ValueError):
            run(m, items, MockBackend(), self.synth["tmp"] / "r", **NOSLEEP)

    def test_stop_file_and_guard(self):
        m, items, *_ = self._setup()
        rd = self.synth["tmp"] / "rg"
        out = run(m, items, MockBackend(), rd, guard=lambda: "HospitalBench running", **NOSLEEP)
        self.assertTrue(out["stop_reason"].startswith("guard:"))
        self.assertEqual(out["new_records"], 0)
        rd.joinpath("STOP").touch()
        self.assertEqual(run(m, items, MockBackend(), rd, **NOSLEEP)["stop_reason"], "stop_file")

    def test_fatal_backend_error_stops_without_record(self):
        m, items, *_ = self._setup()
        rd = self.synth["tmp"] / "rf"
        out = run(m, items, _FailingBackend(FatalBackendError("HTTP 504"), after=3), rd, **NOSLEEP)
        self.assertTrue(out["stop_reason"].startswith("fatal_backend:"))
        self.assertEqual(out["new_records"], 3)
        resumed = run(m, items, MockBackend(), rd, **NOSLEEP)
        self.assertEqual(resumed["total_records"], 36)

    def test_transport_exhaustion_stops_without_record(self):
        m, items, *_ = self._setup(n=4)
        rd = self.synth["tmp"] / "rx"
        out = run(m, items, _FailingBackend(TransportError("connection refused")), rd, **NOSLEEP)
        self.assertTrue(out["stop_reason"].startswith("transport_exhausted:"))
        self.assertEqual(out["new_records"], 0)

    def test_non_retryable_recorded_missing_once(self):
        m, items, *_ = self._setup(n=4)
        rd = self.synth["tmp"] / "rn"
        be = _FailingBackend(NonRetryableFailure("HTTP 502"))
        out = run(m, items, be, rd, **NOSLEEP)
        self.assertIsNone(out["stop_reason"])
        recs = [json.loads(line) for line in open(rd / "responses.jsonl")]
        self.assertTrue(all(r["status"] == "missing" and len(r["attempts"]) == 1 for r in recs))
        self.assertEqual(be.n, len(recs))

    def test_test_purpose_requires_owner_approval(self):
        m, *_ = self._setup()
        m.pop("manifest_sha256")
        m["purpose"] = "test"
        m["manifest_sha256"] = sha256_obj(m)
        tmp = self.synth["tmp"]
        p = tmp / "m.json"
        p.write_text(json.dumps(m))
        bc = tmp / "b.json"
        bc.write_text(json.dumps({"kind": "mock"}))
        with self.assertRaises(SystemExit) as e:
            cli_main(
                [
                    "run",
                    "--benchmark-dir",
                    str(self.synth["bdir"]),
                    "--manifest",
                    str(p),
                    "--backend-config",
                    str(bc),
                    "--run-dir",
                    str(tmp / "x"),
                ]
            )
        self.assertIn("approval", str(e.exception))


if __name__ == "__main__":
    unittest.main()
