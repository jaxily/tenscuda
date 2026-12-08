#!/usr/bin/env bash
# RagMD dual-P150 lanes (no card swap):
#   card0 → Llama-3.2-3B filter  :20001
#   card1 → Mistral Small 3.2 24B extract :20000 (default)
#   RAGMD_EXTRACT_BACKEND=gpt-oss → legacy gpt-oss-20b on card1
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="${HOME}/.local/bin:${PATH}"
TT_MODEL="${HOME}/.local/share/tenstorrent/bin/tt-model"

EXTRACT_BACKEND="${RAGMD_EXTRACT_BACKEND:-mistral}"
GPT_BUNDLE="${RAGMD_GPT_OSS_BUNDLE:-jashansinghTT/gpt-oss-20b-blackhole-fast}"
GPT_PROFILE="${RAGMD_GPT_OSS_PROFILE:-p150-throughput}"
GPT_PORT="${EXTRACT_PORT:-20002}"
GPT_DEVICE="${EXTRACT_DEVICE_ID:-0}"
PRESCREEN_PORT="${PRESCREEN_PORT:-20001}"
PRESCREEN_DEVICE="${PRESCREEN_DEVICE_ID:-0}"
LOG_DIR="${RAGMD_DATA_ROOT:-$HOME/ragmd/data/medical-library}/reports"
mkdir -p "$LOG_DIR"
TS="$(date -u +%Y-%m-%dT%H%MZ)"

echo "=== RagMD dual-P150 bring-up $TS ==="
echo "filter:  Llama-3.2-3B device=$PRESCREEN_DEVICE port=$PRESCREEN_PORT"
if [[ "$EXTRACT_BACKEND" == "mistral" ]]; then
  echo "extract: Mistral-Small-3.2-24B device=$GPT_DEVICE port=$GPT_PORT"
else
  echo "extract: gpt-oss-20b  device=$GPT_DEVICE port=$GPT_PORT profile=$GPT_PROFILE"
fi

if [[ "$EXTRACT_BACKEND" == "gpt-oss" ]]; then
  if command -v tt >/dev/null 2>&1; then
    tt model stop "$GPT_BUNDLE" 2>/dev/null || true
  fi
  docker stop tt-model-gpt-oss-20b-blackhole-fast-p150-throughput 2>/dev/null || true
  docker stop tt-model-gpt-oss-20b-blackhole-fast-p150 2>/dev/null || true
fi
pkill -f "vllm.entrypoints.openai.api_server.*Llama-3.2-3B" 2>/dev/null || true
sleep 2

if [[ "$EXTRACT_BACKEND" == "mistral" ]]; then
  echo "Starting Mistral 24B extract on device $GPT_DEVICE :$GPT_PORT …"
  export EXTRACT_DEVICE_ID="$GPT_DEVICE" EXTRACT_PORT="$GPT_PORT"
  if [[ -n "${RAGMD_MISTRAL_SERVE_CMD:-}" ]]; then
    nohup bash -c "$RAGMD_MISTRAL_SERVE_CMD" >"$LOG_DIR/dual_mistral_24b_${TS}.log" 2>&1 &
  else
  nohup env EXTRACT_DEVICE_ID="$GPT_DEVICE" EXTRACT_PORT="$GPT_PORT" \
    bash "$REPO/scripts/serve_ragmd_mistral_24b.sh" \
    >"$LOG_DIR/dual_mistral_24b_${TS}.log" 2>&1 &
  fi
else
  echo "Starting gpt-oss on device $GPT_DEVICE :$GPT_PORT …"
  if [[ -x "$TT_MODEL" ]]; then
    nohup "$TT_MODEL" serve "$GPT_BUNDLE" \
      --profile "$GPT_PROFILE" \
      --port "$GPT_PORT" \
      --device-id "$GPT_DEVICE" \
      --detach \
      >"$LOG_DIR/dual_gpt_oss_${TS}.log" 2>&1 &
  else
    nohup tt serve "$GPT_BUNDLE" \
      --profile "$GPT_PROFILE" \
      --port "$GPT_PORT" \
      --detach -y -- \
      --max-num-batched-tokens 16384 \
      >"$LOG_DIR/dual_gpt_oss_${TS}.log" 2>&1 &
  fi
fi

echo "Starting 3B filter on device $PRESCREEN_DEVICE :$PRESCREEN_PORT …"
export PRESCREEN_PORT PRESCREEN_DEVICE_ID="$PRESCREEN_DEVICE" TT_METAL_VISIBLE_DEVICES="$PRESCREEN_DEVICE"
nohup bash "$REPO/scripts/serve_llama_32_3b_openai.sh" \
  >"$LOG_DIR/dual_prescreen_3b_${TS}.log" 2>&1 &

wait_url() {
  local url="$1" label="$2" n="${3:-60}"
  for i in $(seq 1 "$n"); do
    if curl -sf -m 5 "$url" >/dev/null 2>&1; then
      echo "$label ready after ${i} polls"
      curl -sS -m 5 "$url" | head -c 180; echo
      return 0
    fi
    echo "wait_${label}_$i"
    sleep 10
  done
  echo "ERROR: $label not ready at $url" >&2
  return 1
}

if [[ "$EXTRACT_BACKEND" == "mistral" ]]; then
  wait_url "http://127.0.0.1:${GPT_PORT}/v1/models" mistral_24b 90
else
  wait_url "http://127.0.0.1:${GPT_PORT}/v1/models" gpt_oss 48
fi
wait_url "http://127.0.0.1:${PRESCREEN_PORT}/v1/models" llama3b 72

if [[ "$EXTRACT_BACKEND" == "mistral" ]]; then
  EXTRACT_JSON='"extract": {"base_url": "http://127.0.0.1:'"${GPT_PORT}"'/v1", "device": "'"${GPT_DEVICE}"'", "model": "mistralai/Mistral-Small-3.2-24B-Instruct-2506"}'
else
  EXTRACT_JSON='"extract": {"base_url": "http://127.0.0.1:'"${GPT_PORT}"'/v1", "device": "'"${GPT_DEVICE}"'", "model": "openai/gpt-oss-20b", "profile": "'"${GPT_PROFILE}"'"}'
fi
cat >"$LOG_DIR/dual_p150_endpoints_${TS}.json" <<EOF
{
  "ts": "$TS",
  "prescreen": {"base_url": "http://127.0.0.1:${PRESCREEN_PORT}/v1", "device": "$PRESCREEN_DEVICE", "model": "unsloth/Llama-3.2-3B-Instruct"},
  ${EXTRACT_JSON}
}
EOF
echo "Wrote $LOG_DIR/dual_p150_endpoints_${TS}.json"
echo "=== dual-P150 ready ==="
echo "export PRESCREEN_BASE_URL=http://127.0.0.1:${PRESCREEN_PORT}/v1"
echo "export EXTRACT_BASE_URL=http://127.0.0.1:${GPT_PORT}/v1"
echo "export SUMMARY_BASE_URL=http://127.0.0.1:${GPT_PORT}/v1"
echo "export RAGMD_LLM_PRESCREEN=1"
