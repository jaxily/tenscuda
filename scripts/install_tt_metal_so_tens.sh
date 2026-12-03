#!/usr/bin/env bash
# On tens: refresh libtt_metal.so after build_metal.sh (correct paths for this tree).
set -euo pipefail
TT="${TT_METAL_HOME:-$HOME/tt-metal}"
BUILT="$TT/build_Release/tt_metal/libtt_metal.so"
DEST="$TT/build_Release/lib/libtt_metal.so"

if [[ ! -f "$BUILT" ]]; then
  echo "missing $BUILT — run: cd $TT && cmake --build build_Release -j\$(nproc) --target tt_metal" >&2
  exit 1
fi

mkdir -p "$(dirname "$DEST")"
cp -f "$BUILT" "$DEST"

for pair in \
  "build_Release/ttnn/_ttnn.so ttnn/ttnn/_ttnn.so" \
  "build_Release/ttnn/_ttnncpp.so ttnn/ttnn/_ttnncpp.so"; do
  read -r src dst <<<"$pair"
  if [[ -f "$TT/$src" ]]; then
    cp -f "$TT/$src" "$TT/$dst"
  fi
done

echo "OK: built $(ls -la "$BUILT")"
echo "     dest  $(ls -la "$DEST")"
if [[ -f "$TT/ttnn/ttnn/_ttnn.so" ]]; then
  echo "     ttnn  $(ls -la "$TT/ttnn/ttnn/_ttnn.so")"
fi
echo "Use: export LD_LIBRARY_PATH=$TT/build_Release/ttnn:$TT/build_Release/lib:\$LD_LIBRARY_PATH"
echo "     export VLLM_PLUGINS=tt,tt_model_registry"
echo "Verify irq: strings $DEST | grep -E 'CQ IRQ wait enabled|TT_METAL_CQ_WAIT_MODE'"