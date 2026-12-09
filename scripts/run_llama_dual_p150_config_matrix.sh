#!/usr/bin/env bash
# Llama 1B / 3B / 8B / 11B on 2×P150 — compare mesh configs (optimized = P150 patches already in tree).
# Configs: device0 only (PCIe ×16), device1 only (PCIe ×1), TP2 over fabric (0+1).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/card_hygiene.sh
source "$REPO/scripts/lib/card_hygiene.sh"
export PATH="${HOME}/.local/bin:${PATH}"

TS="$(date -u +%Y-%m-%dT%H%MZ)"
OUT_JSON="$REPO/results/llama_dual_p150_config_matrix_${TS}.json"
TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
MESH_DESC_DIR="$TT_METAL/tt_metal/fabric/mesh_graph_descriptors"
LOG_DIR="/tmp/llama_dual_p150_${TS}"
MASTER_LOG="${MASTER_LOG:-/tmp/llama_dual_p150_matrix.log}"
mkdir -p "$LOG_DIR" "$REPO/results"
printf '%s\n' "$LOG_DIR" > /tmp/llama_dual_p150_matrix.latest
ln -sfn "$LOG_DIR" /tmp/llama_dual_p150_matrix.dir
: >"$MASTER_LOG"
exec > >(tee -a "$MASTER_LOG") 2>&1

MODELS=(
  "unsloth/Llama-3.2-1B-Instruct|1B"
  "unsloth/Llama-3.2-3B-Instruct|3B"
  "unsloth/Meta-Llama-3.1-8B-Instruct|8B"
  "unsloth/Llama-3.2-11B-Vision-Instruct|11B"
)

# name|mesh_device|visible_devices|mesh_graph_file (empty = default)
# No inter-card fabric cable → skip TP2 (SKIP_FABRIC_TP2=0 to force fabric legs).
SKIP_FABRIC_TP2="${SKIP_FABRIC_TP2:-1}"
CONFIGS=(
  "pcie5_dev0|N150|0|"
  "pcie1_dev1|N150|1|"
)
if [[ "$SKIP_FABRIC_TP2" == "0" ]]; then
  FABRIC_GRAPH="${FABRIC_MESH_GRAPH:-p150_x2_2ch_mesh_graph_descriptor.textproto}"
  if [[ "$FABRIC_GRAPH" == p150_x2_2ch_mesh_graph_descriptor.textproto ]] && [[ -f "$REPO/tt_metal_extra/$FABRIC_GRAPH" ]]; then
    export TT_MESH_GRAPH_DESC_PATH_OVERRIDE="$REPO/tt_metal_extra/$FABRIC_GRAPH"
    CONFIGS+=("fabric_tp2|P150x2|0,1|$FABRIC_GRAPH")
  else
    CONFIGS+=("fabric_tp2|P150x2|0,1|p150_x2_mesh_graph_descriptor.textproto")
  fi
else
  echo "SKIP fabric_tp2 (no inter-P150 link — set SKIP_FABRIC_TP2=0 to try anyway)"
fi

echo "=== dual-P150 config matrix $TS ==="
card_hygiene || true
if command -v tt >/dev/null 2>&1; then
  tt model stop jashansinghTT/gpt-oss-20b-blackhole-fast 2>/dev/null || true
fi
for c in \
  tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc \
  tt-model-gpt-oss-20b-blackhole-fast-p150-throughput \
  tt-model-gpt-oss-20b-blackhole-fast-p150; do
  docker stop "$c" 2>/dev/null || true
done
sleep 3
# UMD opens every local chip even for single-device runs; clear stale locks after serve stop.
rm -f /dev/shm/TT_UMD_LOCK.CHIP_IN_USE_*_PCIe 2>/dev/null || true

if [[ ! -d "$TT_METAL/python_env" ]]; then
  echo "missing $TT_METAL/python_env" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL"
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

# Ensure optimized Llama patches (idempotent if already applied)
if [[ -f "$REPO/scripts/apply_tt_metal_p150_patches.py" ]]; then
  TT_METAL_HOME="$TT_METAL" python "$REPO/scripts/apply_tt_metal_p150_patches.py" 2>/dev/null || true
fi

python3 - "$OUT_JSON" "$TS" <<'PY'
import json, sys
from pathlib import Path
out, ts = sys.argv[1:3]
doc = {
    "ts": ts,
    "host": __import__("os").uname().nodename,
    "patch": "apply_tt_metal_p150_patches (optimized Llama P150 path)",
    "configs": ["pcie5_dev0", "pcie1_dev1"] + ([] if __import__("os").environ.get("SKIP_FABRIC_TP2", "1") != "0" else ["fabric_tp2"]),
    "runs": [],
}
Path(out).write_text(json.dumps(doc, indent=2) + "\n")
PY

run_one() {
  local model="$1"
  local short="$2"
  local cfg_name="$3"
  local mesh="$4"
  local vis="$5"
  local graph="$6"
  local timeout="${7:-2400}"
  local tag="${short}_${cfg_name}"
  echo ""
  echo "=== $tag model=$model mesh=$mesh visible=$vis ==="
  export MESH_DEVICE="$mesh"
  export TT_METAL_VISIBLE_DEVICES="$vis"
  unset TT_MESH_GRAPH_DESC_PATH
  if [[ -n "$graph" ]]; then
    if [[ -f "$REPO/tt_metal_extra/$graph" ]]; then
      export TT_MESH_GRAPH_DESC_PATH="$REPO/tt_metal_extra/$graph"
    elif [[ -f "$MESH_DESC_DIR/$graph" ]]; then
      export TT_MESH_GRAPH_DESC_PATH="$MESH_DESC_DIR/$graph"
    fi
  fi
  export HF_MODEL="$model"
  local log="$LOG_DIR/${tag}.log"
  : >"$log"
  cd "$TT_METAL"
  set +e
  pytest models/ttt_compat/demo/simple_text_demo.py \
    -k "performance and batch-32 and not log-probs" -s --timeout="$timeout" 2>&1 | tee "$log"
  local rc=$?
  set -e
  local agg="" user="" ttft="" chunk="" speed_line=""
  speed_line=$(grep 'Average speed:' "$log" | tail -1 || true)
  user=$(echo "$speed_line" | sed -n 's/.*@ \([0-9.]*\) tok\/s\/user.*/\1/p')
  agg=$(echo "$speed_line" | sed -n 's/.*(\([0-9.]*\) tok\/s throughput).*/\1/p')
  ttft=$(grep 'Average Time to First Token' "$log" | tail -1 | sed -n 's/.*: \([0-9.]*\)ms/\1/p' || true)
  chunk=$(grep -i 'max_prefill_chunk' "$log" | tail -1 | grep -oE '[0-9]{4,}' | tail -1 || true)
  local base_name=""
  base_name=$(python -c "import os,sys; sys.path.insert(0,os.environ['TT_METAL_HOME']); from models.ttt_compat.tt.common import get_base_model_name; print(get_base_model_name('$model'))" 2>/dev/null || echo "?")
  python3 - "$OUT_JSON" "$tag" "$model" "$cfg_name" "$mesh" "$vis" "$graph" "$rc" "$agg" "$user" "$ttft" "$chunk" "$base_name" "$log" <<'PY'
import json, sys
from pathlib import Path
(
    out, tag, model, cfg, mesh, vis, graph, rc, agg, user, ttft, chunk, base, log,
) = sys.argv[1:15]
p = Path(out)
doc = json.loads(p.read_text())
doc.setdefault("runs", []).append({
    "tag": tag,
    "model": model,
    "config": cfg,
    "mesh_device": mesh,
    "visible_devices": vis,
    "mesh_graph": graph or None,
    "pytest_rc": int(rc or 0),
    "aggregate_tok_s": float(agg) if agg else None,
    "tok_s_user": float(user) if user else None,
    "ttft_ms": float(ttft) if ttft else None,
    "max_prefill_chunk_size": int(chunk) if chunk else None,
    "base_model_name": base,
    "log": log,
})
p.write_text(json.dumps(doc, indent=2) + "\n")
print(f"appended {tag} agg={agg} user={user} rc={rc}")
PY
}

for model_line in "${MODELS[@]}"; do
  IFS='|' read -r model short <<<"$model_line"
  tout=2400
  [[ "$short" == "11B" ]] && tout=3600
  for cfg_line in "${CONFIGS[@]}"; do
    IFS='|' read -r cfg_name mesh vis graph <<<"$cfg_line"
    run_one "$model" "$short" "$cfg_name" "$mesh" "$vis" "$graph" "$tout"
  done
done

echo ""
echo "=== complete → $OUT_JSON ==="
python3 - <<PY
import json
from collections import defaultdict
d = json.load(open("$OUT_JSON"))
by = defaultdict(list)
for r in d["runs"]:
    by[r["model"].split("/")[-1]].append(r)
for model, runs in sorted(by.items()):
    print(f"\n--- {model} ---")
    best = max((x for x in runs if x.get("aggregate_tok_s")), key=lambda x: x["aggregate_tok_s"], default=None)
    for r in sorted(runs, key=lambda x: -(x.get("aggregate_tok_s") or 0)):
        print(f"  {r['config']:12} agg={r.get('aggregate_tok_s')} user={r.get('tok_s_user')} rc={r.get('pytest_rc')}")
    if best:
        print(f"  >> fastest: {best['config']} @ {best.get('aggregate_tok_s')} tok/s agg")
PY