#!/usr/bin/env bash
# RagMD production extract: Mistral Small 3.2 24B via native vLLM-TT on one P150.
# Canonical on tens: ~/ragmd/scripts/serve_mistral_prescreen.sh (name is historical).
# Card 0, :20002, served id mistral-small-3.2-24b — MISTRAL_DECODE_IN0_* levers in vLLM plugin.
set -uo pipefail
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" MESH_DEVICE=P150
export HF_MODEL="${HF_MODEL:-$HOME/models/Mistral-Small-3.2-24B-Instruct-2506}"
export TT_METAL_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES:-${EXTRACT_DEVICE_ID:-0}}"
export TT_VISIBLE_DEVICES="${TT_METAL_VISIBLE_DEVICES}"
export TT_METAL_INSPECTOR=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MAX_PREFILL_CHUNK_SIZE=8
export MISTRAL_VLLM_MAX_SEQ_LEN=8192
export MISTRAL_COMPACT_PREFILL=0
export MISTRAL_DECODE_IN0_FF13=1
export MISTRAL_DECODE_IN0_FF2=16
export MISTRAL_FF2_BFP4=0
export MISTRAL_BATCHED_PREFILL=0
unset TT_METAL_CQ_WAIT_SLEEP_US TT_METAL_CQ_WAIT_MODE TT_METAL_CQ_WAIT_SPIN
unset TTNN_CONFIG_OVERRIDES TT_METAL_PROFILER_DIR TT_METAL_DEVICE_PROFILER
PORT="${EXTRACT_PORT:-20002}"
echo "Serving $HF_MODEL as mistral-small-3.2-24b on :$PORT device=$TT_VISIBLE_DEVICES (MESH_DEVICE=$MESH_DEVICE) $(date)"
cd "$HOME"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$HF_MODEL" \
  --served-model-name mistral-small-3.2-24b \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --dtype auto \
  --no-enable-prefix-caching \
  --block-size 32 \
  --additional-config '{"tt":{"trace_mode":"decode_only","trace_region_size":100000000}}'