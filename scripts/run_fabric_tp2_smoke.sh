#!/usr/bin/env bash
# Quick fabric TP2 check: 1B Llama only, fabric_tp2 config (both P150s).
# Stops vLLM on :20002/:20003 if RAGMD_FABRIC_SMOKE_STOP_VLLM=1 (default).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/card_hygiene.sh
source "$REPO/scripts/lib/card_hygiene.sh"
export PATH="${HOME}/.local/bin:${PATH}"

TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
MESH_DESC_DIR="$TT_METAL/tt_metal/fabric/mesh_graph_descriptors"
TS="$(date -u +%Y%m%dT%H%MZ)"
OUT_JSON="$REPO/results/fabric_tp2_smoke_${TS}.json"
LOG_DIR="/tmp/fabric_tp2_smoke_${TS}"
mkdir -p "$LOG_DIR" "$REPO/results"

stop_vllm="${RAGMD_FABRIC_SMOKE_STOP_VLLM:-1}"
mistral_restart="${RAGMD_MISTRAL_RESTART_CMD:-bash $HOME/ragmd/scripts/serve_mistral_prescreen.sh}"
llama_verify_restart="${RAGMD_LLAMA_VERIFY_RESTART_CMD:-bash $HOME/ragmd/scripts/serve_llama_8b_verify_p150_vllm.sh}"

echo "=== fabric TP2 smoke $TS ==="
card_hygiene || true

if [[ "$stop_vllm" == "1" ]]; then
  echo "Stopping vLLM on :20002 / :20003 for exclusive fabric test…"
  pkill -f 'vllm.entrypoints.openai.api_server.*--port 20002' 2>/dev/null || true
  pkill -f 'vllm.entrypoints.openai.api_server.*--port 20003' 2>/dev/null || true
  sleep 5
  rm -f /dev/shm/TT_UMD_LOCK.CHIP_IN_USE_*_PCIe 2>/dev/null || true
fi

# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL"
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
if [[ -f "$REPO/scripts/apply_tt_metal_p150_patches.py" ]]; then
  TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches.py" 2>/dev/null || true
fi

MODEL="unsloth/Llama-3.2-1B-Instruct"
export HF_MODEL="$MODEL"
export MESH_DEVICE="P150x2"
export TT_METAL_VISIBLE_DEVICES="0,1"
# Desktop 2×P150a + one inter-card cable: UMD reports 2 ETH channels (not 4).
# Stock p150_x2_mesh_graph_descriptor.textproto fatals; use lab 2ch descriptor.
FABRIC_MESH_DESC="${FABRIC_MESH_DESC:-$REPO/tt_metal_extra/p150_x2_2ch_mesh_graph_descriptor.textproto}"
if [[ ! -f "$FABRIC_MESH_DESC" ]]; then
  FABRIC_MESH_DESC="$MESH_DESC_DIR/p150_x2_mesh_graph_descriptor.textproto"
fi
export TT_MESH_GRAPH_DESC_PATH="$FABRIC_MESH_DESC"
LOG="$LOG_DIR/1B_fabric_tp2.log"

echo "pytest fabric_tp2 → $LOG"
cd "$TT_METAL"
set +e
pytest models/ttt_compat/demo/simple_text_demo.py \
  -k "performance and batch-32 and not log-probs" -s --timeout=2400 2>&1 | tee "$LOG"
rc=$?
set -e

speed_line=$(grep 'Average speed:' "$LOG" | tail -1 || true)
user=$(echo "$speed_line" | sed -n 's/.*@ \([0-9.]*\) tok\/s\/user.*/\1/p')
agg=$(echo "$speed_line" | sed -n 's/.*(\([0-9.]*\) tok\/s throughput).*/\1/p')

python3 - "$OUT_JSON" "$TS" "$rc" "$agg" "$user" "$LOG" <<'PY'
import json, sys
from pathlib import Path
out, ts, rc, agg, user, log = sys.argv[1:7]
doc = {
    "ts": ts,
    "test": "1B_fabric_tp2_smoke",
    "mesh_device": "P150x2",
    "mesh_graph": "p150_x2_mesh_graph_descriptor.textproto",
    "model": "unsloth/Llama-3.2-1B-Instruct",
    "pytest_rc": int(rc),
    "aggregate_tok_s": float(agg) if agg else None,
    "tok_s_user": float(user) if user else None,
    "log": log,
}
Path(out).write_text(json.dumps(doc, indent=2) + "\n")
print("wrote", out, "rc=", rc)
PY

if [[ "$stop_vllm" == "1" ]]; then
  echo "Restarting RagMD vLLM lanes…"
  nohup bash -c "$mistral_restart" >"$LOG_DIR/restart_mistral.log" 2>&1 &
  nohup bash -c "$llama_verify_restart" >"$LOG_DIR/restart_llama_verify.log" 2>&1 &
fi

echo "=== smoke done rc=$rc json=$OUT_JSON ==="
exit "$rc"