#!/usr/bin/env bash
# On tens: build patched libtt_metal inside gpt-oss base image (glibc 2.35-compatible).
set -euo pipefail

BASE_IMAGE="${BASE_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp}"
OUT_IMAGE="${OUT_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp-cqsleep50}"
CONTAINER="${CONTAINER:-tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$HOME/tt-metal-image-cqsleep50}"
BUILD_DIR="$WORKDIR/build_docker235"
LIB_OUT="$WORKDIR/libtt_metal_glibc235.so"
COMMIT=$(docker image inspect "$BASE_IMAGE" --format '{{index .Config.Labels "org.tenstorrent.tt-model.tt-metal"}}')

[[ -n "$COMMIT" ]] || { echo "missing tt-metal label on $BASE_IMAGE" >&2; exit 1; }

if [[ ! -d "$WORKDIR/tt_metal" ]]; then
  echo "missing $WORKDIR — run build_gpt_oss_docker_cq_sleep50_tens.sh once or create worktree" >&2
  exit 1
fi

CQ="$WORKDIR/tt_metal/impl/dispatch/system_memory_manager.cpp"
if ! grep -q 'cq_wait_backoff(/\*yield_when_unset=\*/true);' "$CQ" 2>/dev/null; then
  python3 "$SCRIPT_DIR/_apply_cq_wait_sleep_patch.py" "$CQ"
fi

echo "=== Build libtt_metal in $BASE_IMAGE (glibc 2.35) ==="
docker run --rm \
  -v "$WORKDIR:/ws:ro" \
  -v "$BUILD_DIR:/ws/build_docker235" \
  -v "$SCRIPT_DIR:/scripts:ro" \
  --user root \
  --entrypoint bash \
  "$BASE_IMAGE" -c '
    set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq cmake ninja-build g++ pkg-config libhwloc-dev
    if [[ ! -f /ws/build_docker235/build.ninja ]]; then
      echo "=== cmake configure (first time in container) ==="
      cmake -S /ws -B /ws/build_docker235 -G Ninja -DCMAKE_BUILD_TYPE=Release
    fi
    rm -f /ws/build_docker235/tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_12_cxx.cxx.o \
          /ws/build_docker235/tt_metal/libtt_metal.so 2>/dev/null || true
    cmake --build /ws/build_docker235 -j"$(nproc)" --target tt_metal
  '

cp -f "$BUILD_DIR/tt_metal/libtt_metal.so" "$LIB_OUT"
strings "$LIB_OUT" | grep -q TT_METAL_CQ_WAIT_SLEEP_US

ART=$(mktemp -d)
cp "$LIB_OUT" "$ART/libtt_metal.so"
cat >"$ART/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
USER root
COPY libtt_metal.so /opt/tt-metal/build/lib/libtt_metal.so
USER 1000:1000
EOF

docker build -t "$OUT_IMAGE" "$ART"

REF=$(docker ps -aq --filter "name=$CONTAINER" | head -1)
OLD="${REF:-$CONTAINER}"
DOCKER_IMAGE="$OUT_IMAGE" MOUNT_SO=0 bash "$SCRIPT_DIR/gpt_oss_docker_cq_sleep50_tens.sh"

echo "=== Done: $OUT_IMAGE ==="