#!/usr/bin/env bash
# On tens: resumable wget -c of Mistral Small 3.2 (skip consolidated duplicate).
set -euo pipefail
DEST="${DEST:-$HOME/models/Mistral-Small-3.2-24B-Instruct-2506}"
TOKEN="$(cat "$HOME/.cache/huggingface/token")"
BASE="https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/resolve/main"
mkdir -p "$DEST/logs"
cd "$DEST"

small=(
  .gitattributes README.md SYSTEM_PROMPT.txt config.json
  generation_config.json params.json tekken.json model.safetensors.index.json
)
for f in "${small[@]}"; do
  echo "=== $f ==="
  wget -c --tries=0 --timeout=30 --waitretry=5 \
    --header="Authorization: Bearer $TOKEN" \
    -O "$f" "$BASE/$f"
done

pids=()
for i in 01 02 03 04 05 06 07 08 09 10; do
  f="model-000${i}-of-00010.safetensors"
  echo "=== start $f ==="
  wget -c --tries=0 --timeout=60 --waitretry=5 \
    --header="Authorization: Bearer $TOKEN" \
    -O "$f" "$BASE/$f" >"logs/$f.log" 2>&1 &
  pids+=("$!")
done

echo "waiting on ${#pids[@]} shard downloads: ${pids[*]}"
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    echo "WARN: wget pid $pid failed" >&2
    fail=1
  fi
done

du -sh "$DEST"
ls -lh model-*.safetensors
if [[ "$fail" -eq 0 ]]; then
  echo DONE > /tmp/mistral32_wget.done
  echo "OK: all shards"
else
  echo "PARTIAL — re-run this script; wget -c will resume" >&2
  exit 1
fi
