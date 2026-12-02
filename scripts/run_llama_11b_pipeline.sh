#!/usr/bin/env bash
# Download Llama-3.2-11B-Vision if needed, then run P150 tune matrix.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$REPO/results/logs"
export PATH="${HOME}/.local/bin:${PATH}"
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
# shellcheck disable=SC1091
source "${TT_METAL_HOME:-$HOME/tt-metal}/python_env/bin/activate"

# Prefer Unsloth mirror (ungated). Override with HF_MODEL=meta-llama/... if approved.
MODEL="${HF_MODEL:-unsloth/Llama-3.2-11B-Vision-Instruct}"
SAFE_NAME="${MODEL//\//--}"
CACHE_HINT="$HOME/.cache/huggingface/hub/models--${SAFE_NAME}"
WEIGHT_COUNT=0
if [[ -d "$CACHE_HINT" ]]; then
  WEIGHT_COUNT="$(find "$CACHE_HINT" -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ' || true)"
fi
echo "=== 11B pipeline $(date -Is) model=$MODEL weights=${WEIGHT_COUNT} ==="
if [[ "${WEIGHT_COUNT:-0}" -lt 1 ]]; then
  echo "Downloading $MODEL …"
  python -c "from huggingface_hub import snapshot_download; import os; print(snapshot_download('$MODEL', token=os.environ.get('HF_TOKEN')))" \
    2>&1 | tee "$REPO/results/logs/llama11b_download.log"
else
  echo "HF safetensors present under $CACHE_HINT"
fi
export HF_MODEL="$MODEL"
exec bash "$REPO/scripts/run_llama_11b_p150_matrix.sh"
