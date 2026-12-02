#!/usr/bin/env bash
# Close fused decode gap trace + fused c=4 GATE_UP A/B on tens; restores throughput serve.
set -euo pipefail
REPO="${REPO:-$HOME/tenscuda}"
cd "$REPO"
export PATH="${HOME}/.local/bin:${PATH}"
BUNDLE="jashansinghTT/gpt-oss-20b-blackhole-fast"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
OUTDIR="$REPO/results"
PATCH="$REPO/results/patches/fused_b1_config.py"
NAME=tt-gpt-oss-bottleneck
export GPTOSS_TT_CONFIG='{"trace_region_size":786432000,"trace_mode":"all"}'

echo "=== stop serve for offline trace ==="
tt model stop "$BUNDLE" 2>/dev/null || true
sleep 2

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --name "$NAME" \
  --user 1000:1000 \
  --device /dev/tenstorrent/0:/dev/tenstorrent/0 \
  --ipc host \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  --volume "$OUTDIR":/results \
  --volume "$REPO/scripts":/scripts:ro \
  --volume "${HOME}/.cache/huggingface:/hf" \
  --env GPT_OSS_20B_SNAPSHOT=/hf/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee \
  --env MESH_DEVICE=P150 --env TT_METAL_VISIBLE_DEVICES=0 \
  --env TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto \
  --env GPT_OSS_20B_FUSED_B1=1 --env GPT_OSS_20B_FUSED_B1_TP1=1 \
  --env GPT_OSS_20B_TP1_ND_EXPERTS=balanced --env GPT_OSS_20B_FUSED_EXPERT_DTYPE=bfp8 \
  --env GPTOSS_TT_CONFIG \
  --entrypoint bash \
  tt-model/gpt-oss-20b-fast:1773301189d9-dp \
  -lc 'sleep infinity'

JSON="gpt_oss_dark_gap_${STAMP}.json"
LOG="$OUTDIR/gpt_oss_dark_gap_${STAMP}.log"
echo "=== dark-gap trace -> $JSON ==="
docker exec -e GPTOSS_TT_CONFIG="$GPTOSS_TT_CONFIG" "$NAME" bash -lc '
  cd /opt/tt-metal
  export PYTHONPATH=/opt/tt-metal TT_METAL_HOME=/opt/tt-metal MESH_DEVICE=P150 TT_METAL_VISIBLE_DEVICES=0
  export GPT_OSS_20B_FUSED_B1=1 GPT_OSS_20B_FUSED_B1_TP1=1 GPT_OSS_20B_TP1_ND_EXPERTS=balanced
  export GPT_OSS_20B_FUSED_EXPERT_DTYPE=bfp8 GPT_OSS_20B_SNAPSHOT=/hf/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee
  python3 /scripts/gpt_oss_fused_b1_bottleneck_trace.py \
    --out /results/'"$JSON"' \
    --lm-vocabs 201088 --lm-readers 1 \
    --sdpa-positions 128,2048 --sdpa-k-chunks 128,256
' 2>&1 | tee "$LOG" | tail -80

docker rm -f "$NAME" >/dev/null

ladder_once() {
  local tag="$1"
  python3 "$REPO/scripts/gpt_oss_throughput_ladder.py" \
    --levels 4 --max-tokens 64 --warmup 5 --sleep-between 2 \
    --out "$OUTDIR/gpt_oss_c4_${tag}_${STAMP}.json" || true
}

wait_api() {
  for i in $(seq 1 60); do
    curl -sf http://127.0.0.1:20000/v1/models >/dev/null && return 0
    sleep 10
  done
  return 1
}

serve_fused_stock() {
  tt model stop "$BUNDLE" 2>/dev/null || true
  sleep 2
  tt serve "$BUNDLE" --profile p150 --detach -y
  wait_api
}

serve_fused_gate1() {
  tt model stop "$BUNDLE" 2>/dev/null || true
  sleep 2
  line="$(tt serve "$BUNDLE" --profile p150 --print -- 2>/dev/null | awk '/^docker run /{print; exit}')"
  name=$(echo "$line" | sed -n 's/.*--name \([^ ]*\).*/\1/p')
  docker rm -f "$name" 2>/dev/null || true
  mount="--volume ${PATCH}:/opt/tt-metal/models/autoports/openai_gpt_oss_20b/tt/fused_b1/config.py:ro"
  line="${line// --publish / ${mount} --env GPT_OSS_20B_GATE_UP_READERS=1 --env GPT_OSS_20B_DOWN_READERS=1 --publish }"
  eval "$line"
  wait_api
}

echo "=== c=4 A/B stock fused p150 ==="
serve_fused_stock
ladder_once stock_run1
ladder_once stock_run2

echo "=== c=4 A/B GATE_UP=1 patched config ==="
serve_fused_gate1
ladder_once gate1_run1
ladder_once gate1_run2

AB="$OUTDIR/gpt_oss_c4_gate1_ab_${STAMP}.json"
python3 - <<PY
import json, glob
from pathlib import Path
paths = sorted(Path("$OUTDIR").glob("gpt_oss_c4_*_${STAMP}.json"))
out = {"stamp": "$STAMP", "runs": []}
for p in paths:
    out["runs"].append({"file": p.name, "data": json.loads(p.read_text())})
Path("$AB").write_text(json.dumps(out, indent=2))
print("wrote", "$AB")
PY

echo "=== restore throughput ==="
tt model stop "$BUNDLE" 2>/dev/null || true
sleep 2
tt serve "$BUNDLE" --profile p150-throughput --detach -y -- --max-num-batched-tokens 16384
echo "DONE dark=$JSON c4=$AB"