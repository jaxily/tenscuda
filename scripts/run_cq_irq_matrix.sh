#!/usr/bin/env bash
# On tens: A/B baseline vs sleep50 vs irq (device 0, :18080). ~15–25 min (3× model load).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LAB="${CQ_IRQ_LAB:-$HOME/cq-irq-lab}"
PROBE="${PROBE:-$REPO/scripts/cq_wait_cpuheat_probe.py}"
[[ -f "$PROBE" ]] || PROBE="$LAB/cq_wait_cpuheat_probe.py"
SERVE="${SERVE:-$LAB/serve_llama_18080_irq_test.sh}"
PORT="${PORT:-18080}"
DATE="${DATE:-$(date +%Y-%m-%d)}"
OUT_DIR="${OUT_DIR:-$REPO/results/cpuheat_${DATE}}"
BASELINE_REF="${BASELINE_REF:-$REPO/results/cpuheat_2026-12-02/cpuheat_baseline.json}"
LOG_ROOT="/tmp/cq_wait_matrix"
mkdir -p "$OUT_DIR" "$LOG_ROOT"

stop_18080() {
  pkill -TERM -f "api_server.*--port $PORT" 2>/dev/null || true
  sleep 2
  pkill -9 -f "api_server.*--port $PORT" 2>/dev/null || true
  python3 - <<'PY'
import os, signal, time
dev = "/dev/tenstorrent/0"
pids = []
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    pid = int(name)
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            if os.readlink(f"/proc/{pid}/fd/{fd}") == dev:
                comm = open(f"/proc/{pid}/comm").read().strip()
                if comm == "VLLM::EngineCor" or "vllm" in open(f"/proc/{pid}/cmdline", "rb").read().decode(
                    "latin-1"
                ):
                    pids.append(pid)
                break
    except OSError:
        pass
for pid in set(pids):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
time.sleep(2)
for pid in set(pids):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
PY
}

wait_health() {
  local tries="${1:-240}"
  for _ in $(seq 1 "$tries"); do
    if curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; then
      return 0
    fi
    sleep 5
  done
  return 1
}

run_mode() {
  local mode="$1"
  local log="$LOG_ROOT/serve_${mode}.log"
  stop_18080
  : >"$log"

  export TT_VISIBLE_DEVICES=0 TT_METAL_VISIBLE_DEVICES=0
  unset TT_METAL_CQ_WAIT_SLEEP_US
  unset TT_METAL_CQ_WAIT_MODE
  case "$mode" in
    baseline) ;;
    sleep50) export TT_METAL_CQ_WAIT_SLEEP_US=50 ;;
    irq) export TT_METAL_CQ_WAIT_MODE=irq ;;
    *) echo "unknown mode $mode" >&2; return 1 ;;
  esac

  export LD_LIBRARY_PATH="$HOME/tt-metal/build_Release/ttnn:$HOME/tt-metal/build_Release/lib:${LD_LIBRARY_PATH:-}"
  export VLLM_PLUGINS=tt,tt_model_registry
  export MODEL="${MODEL:-unsloth/Meta-Llama-3.1-8B-Instruct}"
  export HF_MODEL="$MODEL"
  if [[ -f "$HOME/.cache/huggingface/token" ]]; then
    HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
    export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
  fi

  echo "=== starting serve mode=$mode (log $log) ==="
  nohup bash "$SERVE" >"$log" 2>&1 &
  local apid=$!
  echo "$apid" >"$LOG_ROOT/serve_${mode}.pid"

  if ! wait_health; then
    echo "serve failed mode=$mode" >&2
    tail -40 "$log" >&2
    return 1
  fi
  if [[ "$mode" == "irq" ]]; then
    if ! grep -q "CQ IRQ wait enabled" "$log" 2>/dev/null; then
      echo "WARN: CQ IRQ wait string not in $log (check lab KMD + libtt_metal)" >&2
    fi
  fi

  local ecpid
  ecpid=$(python3 -c "
import os
dev='/dev/tenstorrent/0'
for name in os.listdir('/proc'):
    if not name.isdigit(): continue
    pid=int(name)
    try:
        if 'EngineCore' not in open(f'/proc/{pid}/comm').read(): continue
        for fd in os.listdir(f'/proc/{pid}/fd'):
            if os.readlink(f'/proc/{pid}/fd/{fd}')==dev:
                print(pid); raise SystemExit
    except Exception:
        pass
")
  echo "EngineCore pid=$ecpid mode=$mode"

  python3 "$PROBE" \
    --port "$PORT" \
    --model llama-test \
    --label "$mode" \
    --out "$OUT_DIR/cq_wait_${mode}.json" \
    ${BASELINE_REF:+--baseline-json "$BASELINE_REF"}

  stop_18080
}

MODES="${MODES:-baseline sleep50 irq}"
for m in $MODES; do
  run_mode "$m"
done

python3 - <<'PY' "$OUT_DIR"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for p in sorted(out.glob("cq_wait_*.json")):
    d = json.loads(p.read_text())
    s = d["summary"]
    rows.append((s["label"], s.get("light_cpu_pct"), s.get("during_cpu_mean"), s.get("bench_tok_s_mean")))
print("mode\tlight_cpu%\tduring_cpu%\ttok/s_mean")
for r in rows:
    print(f"{r[0]}\t{r[1]:.1f}\t{r[2]:.1f}\t{r[3]:.2f}")
bl = out / "cq_wait_baseline.json"
if bl.is_file() and (out / "cq_wait_irq.json").is_file():
    b = json.loads(bl.read_text())["summary"]
    i = json.loads((out / "cq_wait_irq.json").read_text())["summary"]
    if b.get("light_cpu_pct") and i.get("light_cpu_pct"):
        print(f"\nirq vs baseline light_cpu: {100*(i['light_cpu_pct']/b['light_cpu_pct']-1):+.1f}%")
    if b.get("bench_tok_s_mean") and i.get("bench_tok_s_mean"):
        print(f"irq vs baseline tok/s: {100*(i['bench_tok_s_mean']/b['bench_tok_s_mean']-1):+.2f}%")
PY

echo "Results in $OUT_DIR"