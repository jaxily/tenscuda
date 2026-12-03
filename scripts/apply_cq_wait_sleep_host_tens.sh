#!/usr/bin/env bash
# On tens: patch host tt-metal, rebuild libtt_metal, install for vLLM/graph work.
set -euo pipefail

TT="${TT_METAL_HOME:-$HOME/tt-metal}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-$(nproc)}"

CQ=""
DISPATCH="${TT}/tt_metal/impl/dispatch"
for candidate in cq_backing.cpp system_memory_manager.cpp; do
  f="${DISPATCH}/${candidate}"
  if [[ -f "$f" ]] && grep -q 'loop_and_wait_with_timeout' "$f"; then
    CQ="$f"
    break
  fi
done
[[ -n "$CQ" ]] || { echo "no dispatch wait file under $TT" >&2; exit 1; }

echo "=== Patch $CQ ==="
python3 "$SCRIPT_DIR/_apply_cq_wait_sleep_patch.py" "$CQ"

echo "=== Build libtt_metal ==="
obj="${CQ#"$TT"/}"
obj="${obj%.cpp}.o"
rm -f "$TT/build_Release/tt_metal/libtt_metal.so" \
  "$TT/build_Release/tt_metal/CMakeFiles/tt_metal.dir/${obj}" 2>/dev/null || true
cmake --build "$TT/build_Release" -j"$JOBS" --target tt_metal
bash "$SCRIPT_DIR/install_tt_metal_so_tens.sh"

if grep -q cq_wait_spin_budget "$CQ" && strings "$TT/build_Release/lib/libtt_metal.so" | grep -q TT_METAL_CQ_WAIT_SPIN; then
  echo "OK: spin-then-sleep (unset env => 50µs after spin; TT_METAL_CQ_WAIT_SLEEP_US=0 => stock)"
else
  echo "WARN: verify TT_METAL_CQ_WAIT_* in source/strings" >&2
fi