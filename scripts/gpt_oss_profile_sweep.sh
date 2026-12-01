#!/usr/bin/env bash
# A/B serve profiles for gpt-oss-20b on tens; writes results/gpt_oss_tune_*.json
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
export PATH="${HOME}/.local/bin:${PATH}"
BUNDLE="${BUNDLE:-jashansinghTT/gpt-oss-20b-blackhole-fast}"
TS="$(date -u +%Y-%m-%dT%H%MZ)"
LOG="${LOG:-results/gpt_oss_tune_${TS}.log}"
mkdir -p results
exec > >(tee -a "$LOG") 2>&1

serve_profile() {
  local prof="$1"
  echo "=== stop + serve profile=${prof} $(date -Is) ==="
  tt model stop "$BUNDLE" 2>/dev/null || true
  sleep 3
  tt serve "$BUNDLE" --profile "$prof" --device p150
  for i in $(seq 1 20); do
  curl -sf -m 5 http://127.0.0.1:20000/v1/models >/dev/null && break
  echo "wait_api $i"
  sleep 15
  done
  curl -sf -m 5 http://127.0.0.1:20000/v1/models >/dev/null || {
    echo "ABORT: API not up after serve profile=${prof}"
    return 1
  }
}

run_ladder() {
  local tag="$1"
  shift
  local out="results/gpt_oss_tune_${tag}_${TS}.json"
  echo "=== ladder tag=${tag} -> ${out} ==="
  python3 scripts/gpt_oss_throughput_ladder.py --out "$out" "$@"
  echo "wrote ${out}"
}

echo "=== gpt_oss_profile_sweep ${TS} bundle=${BUNDLE} ==="

serve_profile p150
run_ladder "p150_fused_warm5" --warmup 5 --levels 1,2,3,4 --max-tokens 128

serve_profile p150-throughput
run_ladder "throughput_std" --warmup 2 --levels 1,8,32 --max-tokens 128
run_ladder "throughput_mt256" --warmup 1 --levels 1,8,32 --max-tokens 256

echo "=== sweep done $(date -Is) log=${LOG} ==="