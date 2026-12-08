#!/usr/bin/env bash
# RagMD extract lane: Mistral Small 3.2 24B Instruct on one P150 (text GraphRAG).
#
# Stack: tt-metal ttt_compat (L1 tune + 3.2→3.1 alias). OpenAI /v1 serving is
# site-specific — set RAGMD_MISTRAL_SERVE_CMD to your live command on tens.
#
# Env (RagMD graphrag-local):
#   EXTRACT_BASE_URL=http://127.0.0.1:${EXTRACT_PORT:-20000}/v1
#   EXTRACT_MODEL=mistralai/Mistral-Small-3.2-24B-Instruct-2506
#
# Upstream (when merged): tenstorrent/tt-metal — no apply_* scripts needed.
# Lab probe: bash scripts/run_mistral_small_32_p150_probe.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
export HF_MODEL="${HF_MODEL:-${RAGMD_EXTRACT_HF:-$HOME/models/Mistral-Small-3.2-24B-Instruct-2506}}"
export EXTRACT_MODEL="${EXTRACT_MODEL:-mistralai/Mistral-Small-3.2-24B-Instruct-2506}"
export EXTRACT_PORT="${EXTRACT_PORT:-20000}"
export TT_METAL_VISIBLE_DEVICES="${EXTRACT_DEVICE_ID:-${TT_METAL_VISIBLE_DEVICES:-0}}"
export MESH_DEVICE="${MESH_DEVICE:-P150}"

if [[ "${RAGMD_SKIP_MISTRAL_PATCHES:-0}" != "1" ]]; then
  bash "$REPO/scripts/apply_mistral_p150_tt_metal.sh"
fi

if [[ -n "${RAGMD_MISTRAL_SERVE_CMD:-}" ]]; then
  echo "Running RAGMD_MISTRAL_SERVE_CMD …"
  # shellcheck disable=SC2090
  eval "$RAGMD_MISTRAL_SERVE_CMD"
  exit $?
fi

cat >&2 <<EOF
No serve command configured.

On tens, capture the OpenAI-compatible command you use for RagMD extract, then e.g.:

  export RAGMD_MISTRAL_SERVE_CMD='… your tt serve / vLLM-TT / inference-server launch …'
  bash $REPO/scripts/serve_ragmd_mistral_24b.sh

Or document it in docs/RAGMD_MISTRAL_24B.md.

Patches are applied; quick health check is the tt-metal probe (stops other card users):

  bash $REPO/scripts/run_mistral_small_32_p150_probe.sh

EOF
exit 1