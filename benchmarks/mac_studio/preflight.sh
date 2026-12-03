#!/usr/bin/env bash
# READ-ONLY preflight. Never starts, stops, signals or reconfigures a process; never connects to 127.0.0.1:8080.
# Exit 0 = clear; 10 = overlapping workload or unhealthy gateway; 11 = config problem.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/config.env" ] && source "$HERE/config.env"
OUT="${1:-/dev/stdout}"
{
echo "=== pravida-eval preflight $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "--- host"; sw_vers 2>/dev/null; sysctl -n machdep.cpu.brand_string hw.model hw.memsize 2>/dev/null; uname -a
echo "--- load"; uptime
echo "--- memory_pressure"; memory_pressure -Q 2>/dev/null || vm_stat 2>/dev/null | head -12
echo "--- listeners on 8080 (engine) / 8081 (gateway) - socket state only"
lsof -nP -iTCP:8080 -iTCP:8081 2>/dev/null | awk '{print $1, $2, $8, $9, $10}'
echo "--- benchmark dir"; ls -ld "${PRAVIDA_BENCHMARK_DIR:-<unset>}" 2>&1; df -h "${PRAVIDA_BENCHMARK_DIR:-/}" 2>/dev/null | tail -1
} > "$OUT"
[ -n "${PRAVIDA_BENCHMARK_DIR:-}" ] || { echo "PRAVIDA_BENCHMARK_DIR unset" >&2; exit 11; }
if [ -n "${PRAVIDA_GATEWAY_BEARER_FILE:-}" ]; then
  [ -f "$PRAVIDA_GATEWAY_BEARER_FILE" ] || { echo "bearer file missing" >&2; exit 11; }
  perm=$(stat -f %Lp "$PRAVIDA_GATEWAY_BEARER_FILE" 2>/dev/null || stat -c %a "$PRAVIDA_GATEWAY_BEARER_FILE")
  [ "$perm" = "600" ] || { echo "bearer file must be chmod 600 (is $perm)" >&2; exit 11; }
fi
"$HERE/guard.sh" >> "$OUT" 2>&1
rc=$?
[ $rc -eq 0 ] && echo "PREFLIGHT: clear" >> "$OUT" || echo "PREFLIGHT: BLOCKED - do not start" >> "$OUT"
exit $rc
