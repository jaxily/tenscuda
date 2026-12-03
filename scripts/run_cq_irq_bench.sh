#!/usr/bin/env bash
# Probe current serve on :PORT (must already run with matching CQ env).
set -euo pipefail

MODE="${1:-irq}"
PORT="${PORT:-18080}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PROBE="$REPO/scripts/cq_wait_cpuheat_probe.py"
DATE="${DATE:-2026-12-02}"
OUT_DIR="${OUT_DIR:-$REPO/results/cpuheat_${DATE}}"
BASELINE="${BASELINE:-$REPO/results/cpuheat_2026-12-02/cpuheat_baseline.json}"

mkdir -p "$OUT_DIR"
if [[ "$MODE" == "irq" ]]; then
  export TT_METAL_CQ_WAIT_MODE="${TT_METAL_CQ_WAIT_MODE:-irq}"
  unset TT_METAL_CQ_WAIT_SLEEP_US
elif [[ "$MODE" == "sleep50" ]]; then
  unset TT_METAL_CQ_WAIT_MODE
  export TT_METAL_CQ_WAIT_SLEEP_US="${TT_METAL_CQ_WAIT_SLEEP_US:-50}"
else
  unset TT_METAL_CQ_WAIT_MODE TT_METAL_CQ_WAIT_SLEEP_US
fi

if ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
  echo "No healthy serve on :$PORT — start serve_llama_18080_irq_test.sh first" >&2
  exit 1
fi

OUT="$OUT_DIR/cq_irq_bench_${MODE}.json"
python3 "$PROBE" --port "$PORT" --model llama-test --label "$MODE" --out "$OUT" \
  ${BASELINE:+--baseline-json "$BASELINE"}
echo "Wrote $OUT"