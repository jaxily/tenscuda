#!/usr/bin/env bash
# Llama-3.2-1B / 3B P150 tune matrix (same playbook as 8B).
# Stock vs full patch (Meta alias + P150 prefill + DRAM readers), default + aggressive.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/card_hygiene.sh
source "$REPO/scripts/lib/card_hygiene.sh"
export PATH="${HOME}/.local/bin:${PATH}"

TS="$(date -u +%Y-%m-%dT%H%MZ)"
OUT_JSON="$REPO/results/llama_small_p150_matrix_${TS}.json"
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
AGG_CFG="$REPO/results/configs/aggressive_bfp4_lofi.json"
LOG_DIR="/tmp/llama_small_p150_matrix_${TS}"
mkdir -p "$LOG_DIR" "$REPO/results"

# Prefer Unsloth mirrors (already cached on tens; same Llama-3.2-1B/3B base names).
MODELS=(
  "${HF_MODEL_1B:-unsloth/Llama-3.2-1B-Instruct}"
  "${HF_MODEL_3B:-unsloth/Llama-3.2-3B-Instruct}"
)

echo "=== Llama small P150 matrix $TS ==="
card_hygiene || true
if command -v tt >/dev/null 2>&1; then
  tt model stop jashansinghTT/gpt-oss-20b-blackhole-fast 2>/dev/null || true
  sleep 2
fi
docker stop tt-model-gpt-oss-20b-blackhole-fast-p150-throughput 2>/dev/null || true
docker stop tt-model-gpt-oss-20b-blackhole-fast-p150 2>/dev/null || true

if [[ ! -d "$TT_METAL/python_env" ]]; then
  echo "missing $TT_METAL/python_env" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" MESH_DEVICE=N150
# Prefer stored HF token if present
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

"$TT_METAL/python_env/bin/python" "$REPO/scripts/gen_decoder_precision_configs.py" --out-dir "$REPO/results/configs" >/dev/null || true

echo '{"runs":[],"ts":"'"$TS"'","host":"'"$(hostname)"'"}' >"$OUT_JSON"

run_one() {
  local model="$1"
  local mode="$2"
  local decoder="${3:-}"
  local short
  short=$(echo "$model" | sed 's|.*/||;s/-Instruct//;s/Llama-//')
  local tag="${short}_${mode}"
  [[ -n "$decoder" ]] && tag="${tag}_aggressive"
  echo ""
  echo "=== model=$model patch_mode=$mode decoder=${decoder:-default} tag=$tag ==="
  TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches_selective.py" --mode "$mode"
  local log="$LOG_DIR/${tag}.log"
  : >"$log"
  local -a args=(models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32 and not log-probs" -s --timeout=2400)
  [[ -n "$decoder" && -f "$decoder" ]] && args+=(--decoder_config_file "$decoder")
  cd "$TT_METAL"
  export HF_MODEL="$model"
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
  base_name=$(python -c "import os,sys; sys.path.insert(0,os.environ['TT_METAL_HOME']); from models.ttt_compat.tt.common import get_base_model_name; print(get_base_model_name('$model'))")
  python3 - "$OUT_JSON" "$tag" "$model" "$mode" "$decoder" "$rc" "$agg" "$user" "$ttft" "$chunk" "$base_name" "$log" <<'PY'
import json, sys
from pathlib import Path
out, tag, model, mode, decoder, rc, agg, user, ttft, chunk, base, log = sys.argv[1:13]
p = Path(out)
doc = json.loads(p.read_text()) if p.exists() else {"runs": []}
doc.setdefault("runs", []).append({
    "tag": tag,
    "model": model,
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
p.write_text(json.dumps(doc, indent=2) + "\n")
print(f"appended {tag} agg={agg} user={user} base={base} rc={rc}")
PY
}

for model in "${MODELS[@]}"; do
  run_one "$model" none ""
  run_one "$model" full ""
  if [[ -f "$AGG_CFG" ]]; then
    run_one "$model" none "$AGG_CFG"
    run_one "$model" full "$AGG_CFG"
  fi
done

# Leave 8B production patches (+ 1B/3B prefill/workers) applied
TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches_selective.py" --mode full

echo ""
echo "=== small matrix complete → $OUT_JSON ==="
python3 -c "import json; d=json.load(open('$OUT_JSON'));
print('\n'.join(f\"{r['tag']}: agg={r.get('aggregate_tok_s')} user={r.get('tok_s_user')} rc={r.get('pytest_rc')}\" for r in d['runs']))"
