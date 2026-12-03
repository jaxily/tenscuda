#!/usr/bin/env bash
# IRQ unblock on tens: lab KMD + MSI spike + optional test serve.
# Run ON tens. Requires interactive sudo once for rmmod/insmod.
set -euo pipefail

LAB=~/tt-kmd-lab
IRQ_LAB=~/cq-irq-lab
STOP="${STOP_SERVICES:-1}"

echo "=== Current KMD ==="
modinfo tenstorrent | grep -E 'filename|version'

if [[ "$STOP" == "1" ]]; then
  echo "=== Stopping card holders (Docker :20000 + :18080) ==="
  docker stop tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc 2>/dev/null || true
  pkill -TERM -f 'server_example.*18080' 2>/dev/null || true
  pkill -TERM -f 'api_server.*18080' 2>/dev/null || true
  sleep 2
  for d in /dev/tenstorrent/*; do
    [[ -e "$d" ]] || continue
    pids=$(fuser "$d" 2>/dev/null || true)
    [[ -z "$pids" ]] && continue
    echo "SIGKILL on $d: $pids"
    for pid in $pids; do kill -KILL "$pid" 2>/dev/null || true; done
  done
  sleep 1
fi

if fuser /dev/tenstorrent/* >/dev/null 2>&1; then
  echo "ERROR: devices still in use — free them and re-run" >&2
  fuser -v /dev/tenstorrent/* 2>&1 || true
  exit 1
fi

echo "=== Load lab KMD (sudo) ==="
cd "$LAB"
make -j"$(nproc)"
sudo rmmod tenstorrent
sudo insmod "$LAB/tenstorrent.ko"
if ! modinfo tenstorrent | grep -q 'tt-kmd-lab/tenstorrent.ko'; then
  echo "ERROR: lab KMD not loaded (modinfo still DKMS?) — abort before serve" >&2
  modinfo tenstorrent | grep -E 'filename|version' >&2
  exit 1
fi
modinfo tenstorrent | grep -E 'filename|version'

gcc -O2 -Wall -o "$IRQ_LAB/cq_msi_spike" "$IRQ_LAB/cq_msi_spike.c"
echo "=== MSI + eventfd spike (must print OK) ==="
"$IRQ_LAB/cq_msi_spike" /dev/tenstorrent/0

echo "=== Install tt-metal IRQ lib ==="
bash "$IRQ_LAB/install_tt_metal_so_tens.sh"

if [[ "${START_SERVE:-0}" == "1" ]]; then
  export LD_LIBRARY_PATH=~/tt-metal/build_Release/ttnn:~/tt-metal/build_Release/lib
  export VLLM_PLUGINS=tt,tt_model_registry TT_METAL_CQ_WAIT_MODE=irq TT_VISIBLE_DEVICES=0
  MODEL="${MODEL:-unsloth/Meta-Llama-3.1-8B-Instruct}"
  export MODEL HF_MODEL="$MODEL"
  : >/tmp/serve_irq_unblock.log
  nohup bash "$IRQ_LAB/serve_llama_18080_irq_test.sh" >>/tmp/serve_irq_unblock.log 2>&1 &
  echo "Serve PID=$! log=/tmp/serve_irq_unblock.log"
  echo "Watch: grep 'CQ IRQ wait enabled' /tmp/serve_irq_unblock.log"
  echo "Health: curl -sf http://127.0.0.1:18080/health"
fi

echo "=== Restart production when done ==="
echo "docker start tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc"