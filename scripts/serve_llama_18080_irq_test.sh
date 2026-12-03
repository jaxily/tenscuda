#!/usr/bin/env bash
# Minimal Llama OpenAI serve on :18080 for CQ irq/sleep CPU bench (card 0 only).
set -euo pipefail
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" MESH_DEVICE=N150
export VLLM_PLUGINS="${VLLM_PLUGINS:-tt,tt_model_registry}"
export TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES:-0}"
export TT_METAL_VISIBLE_DEVICES="$TT_VISIBLE_DEVICES"
# libtt_metal + _ttnn/_ttnncpp (same build tree; omit build_Release/ttnn → broken ttnn import)
export LD_LIBRARY_PATH="$TT_METAL/build_Release/ttnn:$TT_METAL/build_Release/lib:${LD_LIBRARY_PATH:-}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
export HF_MODEL="${HF_MODEL:-$MODEL}"
PORT="${PORT:-18080}"
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
echo "CQ wait mode: ${TT_METAL_CQ_WAIT_MODE:-unset} sleep_us: ${TT_METAL_CQ_WAIT_SLEEP_US:-unset}"
echo "Serving $MODEL :$PORT device=$TT_VISIBLE_DEVICES"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name llama-test \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --dtype auto \
  --additional-config '{"tt":{"sample_on_device_mode":"all"}}'