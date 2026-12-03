#!/usr/bin/env bash
# Phase 5 pilot through the v0.2 gateway: (1) synthetic validation, (2) 20-question DEV pilot per benchmark.
# Does NOT run the 200-question test cohorts (needs project-owner approval of the schedule).
# Request/allocation budget at the default caps: 20 items x 6 profiles x 2 benchmarks = 240 requests,
# 272,800 completion tokens allocated (gateway debits the full cap per request).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"; source "$HERE/config.env"
PY="${PRAVIDA_PY:-python3.12}"; cd "$REPO"; export PRAVIDA_BENCHMARK_DIR
STAMP=$(date -u +%Y%m%dT%H%M%SZ); OUT="$PRAVIDA_RUNS_DIR/devpilot_$STAMP"; mkdir -p "$OUT"
grep -q "<" "$PRAVIDA_BACKEND_CONFIG" && { echo "backend config still has <placeholders>"; exit 11; }
DM="$REPO/benchmarks/datasets/data_manifest.json"

echo "[1/5] preflight (read-only)"; "$HERE/preflight.sh" "$OUT/preflight.txt" || { cat "$OUT/preflight.txt"; exit 10; }
echo "[2/5] synthetic validation (unittest, mock backend)"
"$PY" -m unittest discover -s tests -p 'test_eval_*.py' 2>&1 | tee "$OUT/unittest.txt"
echo "[3/5] environment capture"
"$PY" -c "import json,pravida_eval.envcapture as e; print(json.dumps(e.capture(),indent=1))" > "$OUT/environment.json"

for EXP in 18A 18B; do
  case $EXP in 18A) B=medqa;; 18B) B=pubmedqa;; esac
  COH="$REPO/benchmarks/$B/exp${EXP}_${B}_cohorts.json"
  echo "[4/5] freeze + run DEV pilot EXP$EXP"
  "$PY" -m pravida_eval.cli freeze --experiment $EXP --purpose dev --cohorts "$COH" --model-ref "$PRAVIDA_MODEL_REF" \
       --backend-config "$PRAVIDA_BACKEND_CONFIG" --data-manifest "$DM" \
       --profiles $PRAVIDA_PILOT_PROFILES --out "$OUT/manifest_dev_$EXP.json"
  "$PY" -m pravida_eval.cli run --manifest "$OUT/manifest_dev_$EXP.json" --backend-config "$PRAVIDA_BACKEND_CONFIG" \
       --run-dir "$OUT/run_dev_$EXP" --max-wall-s "$PRAVIDA_PILOT_MAX_WALL_S" --guard "$HERE/guard.sh"
  "$PY" -m pravida_eval.cli score --run-dir "$OUT/run_dev_$EXP" > /dev/null
  "$PY" -m pravida_eval.cli audit --run-dir "$OUT/run_dev_$EXP" --data-manifest "$DM" \
       $( [ $EXP = 18B ] && echo --pubmedqa-ori "$PRAVIDA_RAW_DIR/gh_pubmedqa/data/ori_pqal.json" ) || echo "AUDIT FAILED $EXP"
  echo "[5/5] budget projection for 200 items from MEASURED dev latencies"
  "$PY" -m pravida_eval.cli estimate --run-dir "$OUT/run_dev_$EXP" --n-items 200 \
       --n-profiles $(echo $PRAVIDA_PILOT_PROFILES | wc -w) > "$OUT/estimate_$EXP.json"
done
echo "Send back (no credentials): $OUT/{preflight.txt,environment.json,estimate_*.json,run_dev_*/results/aggregate.json,run_dev_*/results/audit.json}"
echo "Raw responses (run_dev_*/responses.jsonl) stay local unless reviewed."
