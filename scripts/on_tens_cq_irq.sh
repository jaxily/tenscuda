#!/usr/bin/env bash
# Run ON tens (interactive sudo OK).
set -euo pipefail

cd ~/tt-kmd-lab
make -j"$(nproc)"

echo "=== Who holds /dev/tenstorrent (rmmod needs this empty)? ==="
pgrep -af 'vllm|EngineCore|tt-server|tt-metal' 2>/dev/null || true
docker ps --format 'table {{.Names}}\t{{.Ports}}' 2>/dev/null | grep -E '20000|18080|tenstorrent' || true
for d in /dev/tenstorrent/*; do
  [[ -e "$d" ]] || continue
  users=$(fuser "$d" 2>/dev/null || true)
  [[ -n "$users" ]] && echo "$d: PIDs $users"
done

stop_tt_holders() {
  if command -v docker >/dev/null 2>&1; then
  for c in tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc; do
      docker stop "$c" 2>/dev/null || true
    done
  fi
  sleep 1
  for d in /dev/tenstorrent/*; do
    [[ -e "$d" ]] || continue
    pids=$(fuser "$d" 2>/dev/null || true)
    [[ -z "$pids" ]] && continue
    echo "Stopping PIDs on $d: $pids"
    for pid in $pids; do
      kill -TERM "$pid" 2>/dev/null || true
    done
  done
  sleep 2
  for d in /dev/tenstorrent/*; do
    [[ -e "$d" ]] || continue
    pids=$(fuser "$d" 2>/dev/null || true)
    [[ -z "$pids" ]] && continue
    echo "SIGKILL PIDs still on $d: $pids"
    for pid in $pids; do
      kill -KILL "$pid" 2>/dev/null || true
    done
  done
  sleep 1
}

if [[ "${STOP_SERVICES:-0}" == "1" ]]; then
  stop_tt_holders
fi

if [[ "${STOP_SERVICES:-0}" != "1" ]]; then
  if fuser /dev/tenstorrent/* >/dev/null 2>&1; then
    cat <<'EOF'

Module reload will FAIL with "tenstorrent is in use" until inference stops.

Production on this box is usually Docker :20000, e.g.:
  docker stop tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc

Then confirm nothing holds the devices:
  fuser -v /dev/tenstorrent/*

Re-run with services stopped:
  STOP_SERVICES=1 bash ~/cq-irq-lab/on_tens.sh

If you accept a brief outage, re-run:
  STOP_SERVICES=1 bash ~/cq-irq-lab/on_tens.sh
(that stops Docker :20000 and SIGTERM/SIGKILL orphaned EngineCore PIDs)

Or stop manually, then run this script again.
EOF
    exit 1
  fi
fi

if fuser /dev/tenstorrent/* >/dev/null 2>&1; then
  echo "ERROR: /dev/tenstorrent still in use after STOP_SERVICES=1" >&2
  fuser -v /dev/tenstorrent/* 2>&1 || true
  exit 1
fi

echo "=== Reloading tt-kmd (brief card outage) ==="
sudo rmmod tenstorrent
sudo insmod ~/tt-kmd-lab/tenstorrent.ko
modinfo tenstorrent | grep -E 'version|filename'

gcc -O2 -Wall -o ~/cq-irq-lab/cq_msi_spike ~/cq-irq-lab/cq_msi_spike.c
~/cq-irq-lab/cq_msi_spike /dev/tenstorrent/0

echo "--- Next: rebuild ~/tt-metal (build_metal.sh), copy libtt_metal.so to lib/, then:"
echo "export TT_METAL_CQ_WAIT_MODE=irq TT_VISIBLE_DEVICES=0"
echo "bash ~/cq-irq-lab/run_cq_irq_bench.sh irq"
echo "--- Restart production when done: docker start tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc"