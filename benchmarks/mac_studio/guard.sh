#!/usr/bin/env bash
# READ-ONLY overlap guard (also `python -m pravida_eval.cli run --guard`). Exit 0 = clear; 10 = busy (prints reason).
# Never signals, stops or reconfigures any process and never contacts the engine on 127.0.0.1:8080.
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/config.env" ] && source "$HERE/config.env"
busy() { echo "busy: $1"; exit 10; }

# 1. Full-model workloads known from this repository (python processes only):
#    production_acceptance.py:33-36 busy regex, plus production acceptance itself and full conversion/audit reads.
#    benchmark_gateway_v02.py is the authorized research path and is deliberately NOT matched.
REPO_PAT='/(run_medmcqa_[^[:space:]/]+|audit_medmcqa_[^[:space:]/]+|medmcqa_[^[:space:]/]+|test_gateway_production|production_acceptance|convert_lingsante_mlx|audit_lingsante_mlx|verify_local_artifacts)\.py([[:space:]]|$)'
BENCH_PAT='/benchmark_[^[:space:]/]+\.py([[:space:]]|$)'
EXTRA="${PRAVIDA_EXTRA_BUSY_PATTERNS:-hospitalbench}"
procs=$(ps -axo pid=,command= | awk -v me="$$" -v pp="$PPID" '$1!=me && $1!=pp' | grep -v -E 'guard\.sh|preflight\.sh')
hits=$( { echo "$procs" | grep -i python | grep -E -- "$REPO_PAT"
          echo "$procs" | grep -i python | grep -E -- "$BENCH_PAT" | grep -v -E '/benchmark_gateway_v02\.py'
          echo "$procs" | grep -Ei -- "$EXTRA"; } | sort -u | head -3 | cut -c1-200 | tr '\n' ';')
[ -n "$hits" ] && busy "$hits"

# 2. Any client connection to the resident engine (8080) other than the one the gateway holds while serving US
#    means someone else is using the model. production_acceptance.py:25-31 requires 8080 to be listener-only.
#    We only read socket state with lsof; we do not connect to 8080.
if command -v lsof >/dev/null 2>&1; then
  gw_pids=" $(pgrep -f 'benchmark_gateway_v02\.py' | tr '\n' ' ') "
  others=$(lsof -nP -iTCP@127.0.0.1:8080 -sTCP:ESTABLISHED -Fpc 2>/dev/null | awk '/^p/{p=substr($0,2)} /^c/{print p, substr($0,2)}' \
    | while read -r pid cmd; do case "$gw_pids" in *" $pid "*) ;; *) echo "$pid $cmd";; esac; done | sort -u)
  # The engine's own accepted sockets appear with the engine pid; ignore the listener's pid.
  eng=$(lsof -nP -iTCP:8080 -sTCP:LISTEN -t 2>/dev/null | head -1)
  others=$(echo "$others" | awk -v e="$eng" 'NF && $1!=e')
  [ -n "$others" ] && busy "non-gateway client connected to engine :8080 ($(echo "$others" | head -2 | tr '\n' ';'))"
fi

# 3. Authorized gateway /health (needs our bearer; read via file, never argv). Busy if a request is active or the
#    ledger latched review_required. Called between items only, so our own request is never in flight here.
if [ -n "${PRAVIDA_GATEWAY_BEARER_FILE:-}" ] && [ -f "$PRAVIDA_GATEWAY_BEARER_FILE" ]; then
  st=$("${PRAVIDA_PY:-python3}" - "${PRAVIDA_GATEWAY_URL:-http://127.0.0.1:8081}" "$PRAVIDA_GATEWAY_BEARER_FILE" <<'PY'
import json, sys, urllib.request
url, bf = sys.argv[1], sys.argv[2]
tok = open(bf).read().strip()
try:
    r = urllib.request.urlopen(urllib.request.Request(url + "/health", headers={"Authorization": "Bearer " + tok}), timeout=5)
    h = json.loads(r.read())
    ok = h.get("status") == "ok" and h.get("busy") is False  # benchmark_gateway_v02.py:340-350
    print("ok" if ok else "status=" + str(h.get("status")) + " busy=" + str(h.get("busy")))
except Exception as e:
    print("unreachable:" + type(e).__name__)
PY
)
  [ "$st" = "ok" ] || busy "gateway health: $st"
fi

[ -f "${PRAVIDA_BENCHMARK_DIR:-/nonexistent}/HOLD" ] && busy "HOLD file present in benchmark dir"
exit 0
