#!/usr/bin/env bash
# Speed + token-accuracy sweep over decoder precision configs on one P150.
# Writes results/tt_metal_decoder_sweep_*.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/card_hygiene.sh
source "$REPO_ROOT/scripts/lib/card_hygiene.sh"

TT_METAL="${TT_METAL_HOME:-$HOME/tt-metal}"
MODEL="${HF_MODEL:-unsloth/Meta-Llama-3.1-8B-Instruct}"
MESH="${MESH_DEVICE:-N150}"
CONFIG_DIR="${DECODER_CONFIG_DIR:-$REPO_ROOT/results/configs}"
TS="$(date -u +%Y-%m-%dT%H%MZ)"
OUT_JSON="$REPO_ROOT/results/tt_metal_decoder_sweep_${TS}.json"
LOG_DIR="${DECODER_SWEEP_LOG_DIR:-/tmp/metal_decoder_sweep_$TS}"

# default = stock performance (no --decoder_config_file)
PRESETS=(default mlp_bfp4_lofi weights_bfp4_hifi_attn aggressive_bfp4_lofi aggressive_bfp4_kv)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --presets)
      IFS=',' read -r -a PRESETS <<<"$2"
      shift 2
      ;;
    --skip-accuracy) SKIP_ACCURACY=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--presets a,b,c] [--skip-accuracy]"
      exit 0
      ;;
    *) echo "Unknown: $1" >&2; exit 2 ;;
  esac
done
SKIP_ACCURACY="${SKIP_ACCURACY:-0}"

mkdir -p "$LOG_DIR" "$REPO_ROOT/results"
card_hygiene || true

# Ensure configs exist
"$TT_METAL/python_env/bin/python" "$REPO_ROOT/scripts/gen_decoder_precision_configs.py" --out-dir "$CONFIG_DIR"

# Meta-Llama vs Llama reference filename bridge (token accuracy)
REF_DIR="$TT_METAL/models/ttt_compat/tests/reference_outputs"
if [[ -f "$REF_DIR/Llama-3.1-8B-Instruct.refpt" && ! -e "$REF_DIR/Meta-Llama-3.1-8B-Instruct.refpt" ]]; then
  ln -sfn Llama-3.1-8B-Instruct.refpt "$REF_DIR/Meta-Llama-3.1-8B-Instruct.refpt"
fi

# shellcheck disable=SC1091
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL" HF_MODEL="$MODEL" MESH_DEVICE="$MESH"
cd "$TT_METAL"

ROWS_JSONL="$LOG_DIR/rows.jsonl"
: >"$ROWS_JSONL"

run_speed() {
  local tag="$1"
  local cfg="${2:-}"
  local log="$LOG_DIR/speed_${tag}.log"
  local args=(models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32 and not log-probs" -s --timeout=1800)
  if [[ -n "$cfg" ]]; then
    args+=(--decoder_config_file "$cfg")
  fi
  echo "=== SPEED $tag ==="
  : >"$log"
  set +e
  pytest "${args[@]}" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  "$TT_METAL/python_env/bin/python" - "$tag" "$cfg" "$log" "$rc" "$ROWS_JSONL" <<'PY'
import json, re, sys
tag, cfg, log, rc, out = sys.argv[1:6]
text = open(log, errors="replace").read()
m = re.search(r"Average speed: ([0-9.]+)ms @ ([0-9.]+) tok/s/user \(([0-9.]+) tok/s throughput\)", text)
ttft = re.search(r"Average Time to First Token \(TTFT\): ([0-9.]+)ms", text)
row = {
    "tag": tag,
    "phase": "speed",
    "decoder_config": cfg or None,
    "rc": int(rc),
    "avg_ms": float(m.group(1)) if m else None,
    "tok_s_user": float(m.group(2)) if m else None,
    "aggregate_tok_s": float(m.group(3)) if m else None,
    "ttft_ms": float(ttft.group(1)) if ttft else None,
    "passed": bool(re.search(r"\bPASSED\b", text)),
    "log": log,
}
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
PY
}

run_acc() {
  local tag="$1"
  local cfg="${2:-}"
  local log="$LOG_DIR/acc_${tag}.log"
  local args=(models/ttt_compat/demo/simple_text_demo.py -k "ci-token-matching and performance" -s --timeout=2400)
  if [[ -n "$cfg" ]]; then
    args+=(--decoder_config_file "$cfg")
  fi
  echo "=== ACC $tag ==="
  : >"$log"
  set +e
  pytest "${args[@]}" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  "$TT_METAL/python_env/bin/python" - "$tag" "$cfg" "$log" "$rc" "$ROWS_JSONL" <<'PY'
import json, re, sys
tag, cfg, log, rc, out = sys.argv[1:6]
text = open(log, errors="replace").read()
top = re.search(r"Top1 Accuracy:\s*([0-9.]+)%,\s*Top5 Accuracy:\s*([0-9.]+)%", text)
row = {
    "tag": tag,
    "phase": "accuracy",
    "decoder_config": cfg or None,
    "rc": int(rc),
    "top1_pct": float(top.group(1)) if top else None,
    "top5_pct": float(top.group(2)) if top else None,
    "metrics_reported": bool(top),
    "log": log,
}
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
PY
}

for tag in "${PRESETS[@]}"; do
  cfg=""
  if [[ "$tag" != "default" ]]; then
    cfg="$CONFIG_DIR/${tag}.json"
    [[ -f "$cfg" ]] || { echo "missing $cfg" >&2; exit 1; }
  fi
  run_speed "$tag" "$cfg"
  sleep 3
  if [[ "$SKIP_ACCURACY" -eq 0 ]]; then
    run_acc "$tag" "$cfg"
    sleep 3
  fi
done

"$TT_METAL/python_env/bin/python" - "$ROWS_JSONL" "$OUT_JSON" "$MODEL" <<'PY'
import json, socket, sys
from datetime import datetime, timezone
from pathlib import Path
rows_path, out_path, model = sys.argv[1:4]
rows = [json.loads(l) for l in Path(rows_path).read_text().splitlines() if l.strip()]
by = {}
for r in rows:
    by.setdefault(r["tag"], {})[r["phase"]] = r
summary = []
for tag, phases in by.items():
    sp, ac = phases.get("speed", {}), phases.get("accuracy", {})
    summary.append({
        "tag": tag,
        "aggregate_tok_s": sp.get("aggregate_tok_s"),
        "tok_s_user": sp.get("tok_s_user"),
        "ttft_ms": sp.get("ttft_ms"),
        "top1_pct": ac.get("top1_pct"),
        "top5_pct": ac.get("top5_pct"),
        "decoder_config": sp.get("decoder_config") or ac.get("decoder_config"),
    })
# Prefer highest aggregate among configs with top1 >= 88 if any; else best aggregate
eligible = [s for s in summary if s.get("top1_pct") is not None and s["top1_pct"] >= 88 and s.get("aggregate_tok_s")]
pick_from = eligible or [s for s in summary if s.get("aggregate_tok_s")]
best = max(pick_from, key=lambda s: s["aggregate_tok_s"]) if pick_from else None
out = {
    "host": socket.gethostname(),
    "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ"),
    "model": model,
    "rows": rows,
    "summary": summary,
    "recommended": best,
    "rule": "max aggregate among top1>=88% if any, else max aggregate",
}
Path(out_path).write_text(json.dumps(out, indent=2) + "\n")
print(out_path)
print(json.dumps({"summary": summary, "recommended": best}, indent=2))
PY

echo "Done → $OUT_JSON (logs $LOG_DIR)"
