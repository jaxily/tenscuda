#!/usr/bin/env bash
# On tens: probe Mistral Small 3.2 via tt-metal 3.1 multimodal path (batch1, no trace).
set -euo pipefail
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
REPO="${REPO:-$HOME/tenscuda}"
MODEL="${HF_MODEL:-$HOME/models/Mistral-Small-3.2-24B-Instruct-2506}"
LOG="${LOG:-$REPO/results/mistral_small_32_p150_probe_$(date -u +%Y%m%dT%H%MZ).log}"
mkdir -p "$(dirname "$LOG")" "$REPO/results"

# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL"
export HF_MODEL="$MODEL"
export MESH_DEVICE="${MESH_DEVICE:-P150}"
export TT_METAL_VISIBLE_DEVICES="${TT_METAL_VISIBLE_DEVICES:-0}"
export TT_VISIBLE_DEVICES="$TT_METAL_VISIBLE_DEVICES"
export MAX_PREFILL_CHUNK_SIZE="${MAX_PREFILL_CHUNK_SIZE:-8}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN
  HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

echo "=== apply 3.2 alias + P150 L1 tune ===" | tee "$LOG"
TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_mistral_small_32_alias.py" 2>&1 | tee -a "$LOG"
TT_METAL_HOME="$TT_METAL" \
  IN0_BLOCK_W="${IN0_BLOCK_W:-2}" \
  DECODE_IN0_BLOCK_W="${DECODE_IN0_BLOCK_W:-1}" \
  MISTRAL_DECODE_DRAM_OUT="${MISTRAL_DECODE_DRAM_OUT:-0}" \
  python "$REPO/scripts/apply_mistral_p150_l1_tune.py" 2>&1 | tee -a "$LOG"
TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_mistral_demo_max_gen.py" 2>&1 | tee -a "$LOG"

# Optional: TTNN_CONFIG_OVERRIDES='{"enable_logging":true,"enable_detailed_buffer_report":true}'
# Never export empty — ttnn rejects "" as invalid JSON.
if [[ -n "${TTNN_CONFIG_OVERRIDES:-}" ]]; then
  export TTNN_CONFIG_OVERRIDES
else
  unset TTNN_CONFIG_OVERRIDES
fi

# Optional di/dt L1 reclaim (may hang on some BH boards — leave off by default)
if [[ -n "${DISABLE_DI_DT_WORKAROUND:-}" ]]; then
  export DISABLE_DI_DT_WORKAROUND
fi

# Stock demo defaults to 500 gen tokens × many prompts → pytest 300s wall.
export MAX_GEN_LEN="${MAX_GEN_LEN:-48}"
PYTEST_TIMEOUT="${PYTEST_TIMEOUT:-1200}"

echo "=== probe $(date -Is) model=$HF_MODEL mesh=$MESH_DEVICE in0=${IN0_BLOCK_W:-2} decode_in0=${DECODE_IN0_BLOCK_W:-1} max_gen=$MAX_GEN_LEN timeout=${PYTEST_TIMEOUT}s ===" | tee -a "$LOG"
cd "$TT_METAL"
# batch1-notrace: lightest bring-up (ids from simple_vision_demo.py)
set +e
pytest models/ttt_compat/demo/simple_vision_demo.py::test_multimodal_demo_text \
  -k "batch1-notrace" \
  -s --tb=short \
  --timeout="$PYTEST_TIMEOUT" \
  2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "=== exit $rc $(date -Is) log=$LOG ===" | tee -a "$LOG"
exit "$rc"
