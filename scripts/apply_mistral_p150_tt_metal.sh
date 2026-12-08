#!/usr/bin/env bash
# Apply tt-metal ttt_compat patches for Mistral-Small 3.2/3.1 24B on 1×P150.
# Idempotent; safe to run before probe or RagMD extract serve.
set -euo pipefail
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if [[ ! -d "$TT_METAL/models/ttt_compat" ]]; then
  echo "TT_METAL_HOME=$TT_METAL missing ttt_compat" >&2
  exit 2
fi

TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_mistral_small_32_alias.py"
TT_METAL_HOME="$TT_METAL" \
  IN0_BLOCK_W="${IN0_BLOCK_W:-2}" \
  DECODE_IN0_BLOCK_W="${DECODE_IN0_BLOCK_W:-1}" \
  MISTRAL_DECODE_DRAM_OUT="${MISTRAL_DECODE_DRAM_OUT:-0}" \
  python "$REPO/scripts/apply_mistral_p150_l1_tune.py"

echo "OK — Mistral-Small 24B P150 tt-metal patches applied under $TT_METAL"