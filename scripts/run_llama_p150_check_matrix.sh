#!/usr/bin/env bash
# Run all Llama-8B P150 email checks: root cause layers + aggressive before/after name fix.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/card_hygiene.sh
source "$REPO/scripts/lib/card_hygiene.sh"
export PATH="${HOME}/.local/bin:${PATH}"

TS="$(date -u +%Y-%m-%dT%H%MZ)"
OUT_JSON="$REPO/results/llama_p150_check_matrix_${TS}.json"
MODEL="${HF_MODEL:-unsloth/Meta-Llama-3.1-8B-Instruct}"
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
AGG_CFG="$REPO/results/configs/aggressive_bfp4_lofi.json"
LOG_DIR="/tmp/llama_p150_matrix_${TS}"
mkdir -p "$LOG_DIR"

echo "=== Llama P150 check matrix $TS ==="
card_hygiene || true
if command -v tt >/dev/null 2>&1; then
  tt model stop jashansinghTT/gpt-oss-20b-blackhole-fast 2>/dev/null || true
  sleep 2
fi

if [[ ! -d "$TT_METAL/python_env" ]]; then
  echo "missing $TT_METAL/python_env" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" HF_MODEL="$MODEL" MESH_DEVICE=N150

"$TT_METAL/python_env/bin/python" "$REPO/scripts/gen_decoder_precision_configs.py" --out-dir "$REPO/results/configs" >/dev/null || true

run_one() {
  local mode="$1"
  local decoder="${2:-}"
  local tag="${mode}"
  [[ -n "$decoder" ]] && tag="${mode}_aggressive"
  echo ""
  echo "=== patch_mode=$mode decoder=${decoder:-default} tag=$tag ==="
  TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches_selective.py" --mode "$mode"
  local log="$LOG_DIR/${tag}.log"
  : >"$log"
  local -a args=(models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32 and not log-probs" -s --timeout=2400)
  [[ -n "$decoder" && -f "$decoder" ]] && args+=(--decoder_config_file "$decoder")
  cd "$TT_METAL"
  set +e
  pytest "${args[@]}" 2>&1 | tee "$log"
  local rc=$?
  set -e
  local agg="" user="" ttft="" chunk=""
  user=$(grep 'Average speed:' "$log" | tail -1 | sed -n 's/.*@ \([0-9.]*\) tok\/s\/user.*/\1/p')
  agg=$(grep 'Average speed:' "$log" | tail -1 | sed -n 's/.*(\([0-9.]*\) tok\/s throughput).*/\1/p')
  ttft=$(grep 'Average Time to First Token' "$log" | tail -1 | sed -n 's/.*: \([0-9.]*\)ms/\1/p')
  chunk=$(grep -i 'max_prefill_chunk' "$log" | tail -1 | grep -oE '[0-9]{4,}' | tail -1 || true)
  local base_name
  base_name=$(python -c "import os; os.environ['TT_METAL_HOME']='$TT_METAL'; import sys; sys.path.insert(0,'$TT_METAL'); from models.ttt_compat.tt.common import get_base_model_name; print(get_base_model_name('$MODEL'))")
  python3 - "$OUT_JSON" "$tag" "$mode" "$decoder" "$rc" "$agg" "$user" "$ttft" "$chunk" "$base_name" "$log" <<'PY'
import json, sys
from pathlib import Path
out, tag, mode, decoder, rc, agg, user, ttft, chunk, base, log = sys.argv[1:12]
doc = {}
p = Path(out)
if p.exists():
    doc = json.loads(p.read_text())
doc.setdefault("runs", []).append({
    "tag": tag,
    "patch_mode": mode,
    "decoder_config": decoder or None,
    "pytest_rc": int(rc or 0),
    "aggregate_tok_s": float(agg) if agg else None,
    "tok_s_user": float(user) if user else None,
    "ttft_ms": float(ttft) if ttft else None,
    "max_prefill_chunk_size": int(chunk) if chunk else None,
    "base_model_name": base,
    "log": log,
})
doc.setdefault("ts", tag.split("_")[-1] if "_" in tag else "")
doc["model"] = "unsloth/Meta-Llama-3.1-8B-Instruct"
doc["host"] = __import__("os").uname().nodename
p.write_text(json.dumps(doc, indent=2) + "\n")
print(f"appended {tag} agg={agg} base={base}")
PY
}

# 1–2 root cause + patch ladder (default decoder)
run_one none ""
run_one meta ""
run_one meta_prefill ""
run_one full ""

# 3 secondary lever: aggressive before vs after name fix
run_one none "$AGG_CFG"
run_one full "$AGG_CFG"

# Restore production patches
TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches_selective.py" --mode full

echo ""
echo "=== matrix complete ==="
echo "wrote $OUT_JSON"
cat "$OUT_JSON"