#!/usr/bin/env bash
# RagMD extract lane: Mistral Small 3.2 24B Instruct on one P150 (native vLLM-TT).
#
# Production (tens): card 0, :20002, served id mistral-small-3.2-24b
# GraphRAG: EXTRACT_BASE_URL=http://127.0.0.1:20002/v1
#
# tt-metal ttt_compat patches apply only to the vision/pytest path; vLLM uses
# MISTRAL_DECODE_IN0_* env — see serve_ragmd_mistral_24b_vllm.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export EXTRACT_MODEL="${EXTRACT_MODEL:-mistral-small-3.2-24b}"
export EXTRACT_PORT="${EXTRACT_PORT:-20002}"
export TT_METAL_VISIBLE_DEVICES="${EXTRACT_DEVICE_ID:-${TT_METAL_VISIBLE_DEVICES:-0}}"

if [[ -n "${RAGMD_MISTRAL_SERVE_CMD:-}" ]]; then
  # shellcheck disable=SC2090
  eval "$RAGMD_MISTRAL_SERVE_CMD"
  exit $?
fi

exec bash "$REPO/scripts/serve_ragmd_mistral_24b_vllm.sh"