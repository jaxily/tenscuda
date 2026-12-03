#!/usr/bin/env bash
# On tens: build gpt-oss image with CQ sleep50 libtt_metal matched to the base image's tt-metal rev.
set -euo pipefail

BASE_IMAGE="${BASE_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp}"
OUT_IMAGE="${OUT_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp-cqsleep50}"
CONTAINER="${CONTAINER:-tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${PATCH:-}" ]]; then
  for candidate in \
    "$SCRIPT_DIR/cq_wait_sleep.patch" \
    "$SCRIPT_DIR/../results/cpuheat_2026-12-02/cq_wait_sleep.patch"; do
    if [[ -f "$candidate" ]]; then
      PATCH="$candidate"
      break
    fi
  done
fi
PATCH="${PATCH:-$SCRIPT_DIR/cq_wait_sleep.patch}"
WORKDIR="${WORKDIR:-$HOME/tt-metal-image-cqsleep50}"
SRC_REPO="${SRC_REPO:-$HOME/tt-metal}"
HOST_SO=""

echo "=== Base image: $BASE_IMAGE ==="
META=$(mktemp)
trap 'rm -f "$META"' EXIT

LABEL_COMMIT=$(docker image inspect "$BASE_IMAGE" \
  --format '{{index .Config.Labels "org.tenstorrent.tt-model.tt-metal"}}' 2>/dev/null || true)
if [[ -n "$LABEL_COMMIT" ]] && [[ "$LABEL_COMMIT" != "<no value>" ]]; then
  COMMIT="$LABEL_COMMIT"
  echo "Image tt-metal label: $COMMIT"
else
  timeout 180 docker run --rm --entrypoint sh "$BASE_IMAGE" -c '
    set -e
    ls -la /opt/tt-metal/build/lib/libtt_metal.so
    if [ -d /opt/tt-metal/.git ]; then
      git -C /opt/tt-metal rev-parse HEAD
    fi
  ' 2>&1 | tee "$META"
  COMMIT=$(grep -E '^[0-9a-f]{40}$' "$META" | head -1 || true)
fi
if [[ -z "$COMMIT" ]]; then
  echo "WARN: no tt-metal SHA — set IMAGE_METAL_COMMIT=..." >&2
  COMMIT="${IMAGE_METAL_COMMIT:-}"
fi
if [[ -z "$COMMIT" ]] && [[ -d "$SRC_REPO/.git" ]]; then
  COMMIT=$(git -C "$SRC_REPO" rev-parse HEAD)
fi
[[ -n "$COMMIT" ]] || { echo "cannot determine tt-metal commit" >&2; exit 1; }
echo "Target tt-metal commit: $COMMIT"

git -C "$SRC_REPO" fetch --depth 1 origin "$COMMIT" 2>/dev/null \
  || git -C "$SRC_REPO" fetch origin "$COMMIT" 2>/dev/null \
  || true
if git -C "$SRC_REPO" worktree list --porcelain | grep -q "worktree $WORKDIR"; then
  git -C "$SRC_REPO" worktree remove -f "$WORKDIR" 2>/dev/null || rm -rf "$WORKDIR"
fi
git -C "$SRC_REPO" worktree add -f "$WORKDIR" "$COMMIT"
git -C "$WORKDIR" submodule update --init --recursive

DISPATCH_DIR="$WORKDIR/tt_metal/impl/dispatch"
CQ_FILE=""
for candidate in cq_backing.cpp system_memory_manager.cpp; do
  if [[ -f "$DISPATCH_DIR/$candidate" ]] \
     && grep -q 'loop_and_wait_with_timeout' "$DISPATCH_DIR/$candidate"; then
    CQ_FILE="$DISPATCH_DIR/$candidate"
    break
  fi
done
[[ -n "$CQ_FILE" ]] || { echo "no CQ wait source under $DISPATCH_DIR" >&2; exit 1; }

if ! grep -q 'TT_METAL_CQ_WAIT_SLEEP_US' "$CQ_FILE"; then
  echo "=== Apply CQ sleep patch → $CQ_FILE ==="
  python3 "$SCRIPT_DIR/_apply_cq_wait_sleep_patch.py" "$CQ_FILE"
fi

# Reuse host build tree when same commit and already configured.
if [[ "$(git -C "$SRC_REPO" rev-parse HEAD 2>/dev/null || echo)" == "$COMMIT" ]] \
   && [[ -d "$SRC_REPO/build_Release" ]] \
   && [[ "${FORCE_WORKTREE_BUILD:-0}" != "1" ]]; then
  BUILD_DIR="$SRC_REPO/build_Release"
  echo "=== Reusing $SRC_REPO/build_Release (same commit) ==="
else
  BUILD_DIR="$WORKDIR/build_Release"
  if [[ ! -f "$BUILD_DIR/build.ninja" ]] && [[ ! -f "$BUILD_DIR/Makefile" ]]; then
    echo "=== cmake configure (slow first time) ==="
    (cd "$WORKDIR" && cmake -B build_Release -G Ninja -DCMAKE_BUILD_TYPE=Release)
  fi
fi

echo "=== Build libtt_metal ==="
rm -f "$BUILD_DIR/tt_metal/libtt_metal.so" \
  "$BUILD_DIR/tt_metal/CMakeFiles/tt_metal.dir/impl/dispatch/cq_backing.cpp.o" \
  "$BUILD_DIR/tt_metal/CMakeFiles/tt_metal.dir/impl/dispatch/system_memory_manager.cpp.o" 2>/dev/null || true
cmake --build "$BUILD_DIR" -j"$(nproc)" --target tt_metal
BUILT="$BUILD_DIR/tt_metal/libtt_metal.so"
[[ -f "$BUILT" ]] || { echo "missing $BUILT" >&2; exit 1; }

if ! strings "$BUILT" | grep -q 'cq_wait_spin_budget'; then
  echo "built lib missing CQ wait backoff — abort" >&2
  exit 1
fi
HOST_SO="$BUILT"

ART="$(mktemp -d)"
trap 'rm -f "$META"; rm -rf "$ART"' EXIT
cp -f "$HOST_SO" "$ART/libtt_metal.so"
cat >"$ART/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
USER root
COPY libtt_metal.so /opt/tt-metal/build/lib/libtt_metal.so
# Default-on in libtt_metal; override with -e TT_METAL_CQ_WAIT_SLEEP_US=0 to disable
USER 1000:1000
EOF

echo "=== docker build → $OUT_IMAGE ==="
docker build -t "$OUT_IMAGE" "$ART"
docker image inspect "$OUT_IMAGE" --format '{{.Id}}'

REC="${SCRIPT_DIR}/gpt_oss_docker_cq_sleep50_tens.sh"
if [[ ! -f "$REC" ]]; then
  REC="$HOME/cq-irq-lab/gpt_oss_docker_cq_sleep50_tens.sh"
fi
[[ -f "$REC" ]] || { echo "missing recreate script $REC" >&2; exit 1; }

echo "=== Recreate $CONTAINER on $OUT_IMAGE ==="
DOCKER_IMAGE="$OUT_IMAGE" MOUNT_SO=0 bash "$REC"

echo "=== Verify patched lib in container ==="
docker exec "$CONTAINER" strings /opt/tt-metal/build/lib/libtt_metal.so | grep -m1 TT_METAL_CQ_WAIT_SLEEP_US || true
echo "Done: $OUT_IMAGE"