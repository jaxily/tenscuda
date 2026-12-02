#!/usr/bin/env bash
# OpenAI-compatible Llama-3.2-3B on :20000 for RagMD prescreen (single P150; no gpt-oss).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
MODEL="${PRESCREEN_MODEL:-unsloth/Llama-3.2-3B-Instruct}"
PORT="${PRESCREEN_PORT:-20000}"

if [[ ! -d "$TT_METAL/python_env" ]]; then
  echo "missing $TT_METAL/python_env" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" MESH_DEVICE=N150
TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches_selective.py" --mode full >/dev/null

if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

# vLLM-TT when available; else document-only fallback message.
PLUGIN="${VLLM_TT_PLUGIN:-$HOME/vllm-tt-plugin}"
if [[ -d "$PLUGIN" ]] && python -c "import vllm" 2>/dev/null; then
  exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name "$MODEL" \
  --host 0.0.0.0 \
    --port "$PORT" \
    --max-model-len "${PRESCREEN_MAX_MODEL_LEN:-32768}" \
    --max-num-seqs "${PRESCREEN_MAX_NUM_SEQS:-32}" \
    --dtype auto \
    --additional-config '{"tt":{"sample_on_device_mode":"all"}}'
fi

echo "vLLM-TT not configured. Install vllm + tt plugin or set RAGMD_PRESCREEN_SERVE_CMD to your OpenAI server." >&2
exit 1