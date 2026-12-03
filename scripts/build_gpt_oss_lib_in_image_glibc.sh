#!/usr/bin/env bash
# Build a glibc 2.35-compatible patched libtt_metal inside the gpt-oss image, then
# layer it as a new tag. Does not swap the live container unless SWAP_LIVE=1.
#
# Earlier host-built libs failed in this image: they needed GLIBC_2.38 / GLIBCXX_3.4.32,
# while the image is Ubuntu 22.04 (glibc 2.35). Building with gcc-12 inside the image
# avoids that. cmake also needs libssl-dev and a mount of the worktree's git metadata
# (the worktree .git file points at $HOME/tt-metal/.git) so PROJECT_VERSION is not empty.
set -euo pipefail

BASE_IMAGE="${BASE_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp}"
OUT_IMAGE="${OUT_IMAGE:-tt-model/gpt-oss-20b-fast:1773301189d9-dp-cqsleep}"
BUILDER_IMAGE="${BUILDER_IMAGE:-local/gpt-oss-ttmetal-builder:glibc235}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$HOME/tt-metal-image-cqsleep50}"
SRC_GIT="${SRC_GIT:-$HOME/tt-metal/.git}"
BUILD_DIR="${BUILD_DIR:-$HOME/cq-irq-lab/build-glibc235}"
SWAP_LIVE="${SWAP_LIVE:-0}"
JOBS="${JOBS:-8}"

COMMIT=$(docker image inspect "$BASE_IMAGE" --format '{{index .Config.Labels "org.tenstorrent.tt-model.tt-metal"}}')
[[ -n "$COMMIT" && "$COMMIT" != "<no value>" ]] || { echo "missing tt-metal label on $BASE_IMAGE" >&2; exit 1; }
[[ -d "$WORKDIR/tt_metal" ]] || { echo "missing $WORKDIR — create the image-rev worktree first" >&2; exit 1; }

CQ=""
for candidate in \
  "$WORKDIR/tt_metal/impl/dispatch/system_memory_manager.cpp" \
  "$WORKDIR/tt_metal/impl/dispatch/cq_backing.cpp"; do
  if [[ -f "$candidate" ]] && grep -q 'loop_and_wait_with_timeout' "$candidate"; then
    CQ="$candidate"
    break
  fi
done
[[ -n "$CQ" ]] || { echo "no CQ wait source under $WORKDIR" >&2; exit 1; }
if ! grep -q 'cq_wait_backoff(/\*yield_when_unset=\*/false);' "$CQ"; then
  python3 "$SCRIPT_DIR/_apply_cq_wait_sleep_patch.py" "$CQ"
fi

BUILDER_DIR="$SCRIPT_DIR/gpt-oss-ttmetal-builder"
mkdir -p "$BUILDER_DIR"
cat >"$BUILDER_DIR/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq \
 && apt-get install -y -qq ninja-build gcc-12 g++-12 pkg-config libhwloc-dev git ccache libssl-dev zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*
EOF
docker build -t "$BUILDER_IMAGE" "$BUILDER_DIR"

mkdir -p "$BUILD_DIR"
HOST_UID=$(id -u)
HOST_GID=$(id -g)
GIT_MOUNTS=()
if [[ -e "$SRC_GIT" ]]; then
  GIT_MOUNTS+=(-v "$SRC_GIT:$SRC_GIT:ro")
fi

echo "=== cmake + build libtt_metal in $BUILDER_IMAGE (gcc-12, glibc 2.35) ==="
docker run --rm --user root \
  -v "$WORKDIR:/ws" \
  -v "$BUILD_DIR:/build_out" \
  "${GIT_MOUNTS[@]}" \
  -v /usr/local:/host/local:ro \
  -e CC=gcc-12 -e CXX=g++-12 \
  --entrypoint bash \
  "$BUILDER_IMAGE" -c '
    set -euo pipefail
    export PATH="/host/local/bin:/usr/bin:$PATH"
    git config --global --add safe.directory "*"
    cmake --version | head -1
    cmake -S /ws -B /build_out -G Ninja -DCMAKE_BUILD_TYPE=Release
    rm -f /build_out/tt_metal/impl/CMakeFiles/impl.dir/Unity/unity_12_cxx.cxx.o \
          /build_out/tt_metal/libtt_metal.so 2>/dev/null || true
    cmake --build /build_out -j'"$JOBS"' --target tt_metal
    chown -R '"$HOST_UID:$HOST_GID"' /build_out || true
  '

LIB="$BUILD_DIR/tt_metal/libtt_metal.so"
[[ -f "$LIB" ]] || { echo "missing $LIB" >&2; exit 1; }
strings "$LIB" | grep -q TT_METAL_CQ_WAIT_SLEEP_US || { echo "built lib missing CQ wait backoff" >&2; exit 1; }
if objdump -T "$LIB" | grep -qo "GLIBC_2\.3[8-9]\|GLIBC_2\.[4-9]"; then
  echo "lib requires a newer glibc than Ubuntu 22.04 — abort" >&2
  exit 1
fi
cp -f "$LIB" "$WORKDIR/libtt_metal_glibc235.so"

ART=$(mktemp -d)
trap 'rm -rf "$ART"' EXIT
cp -f "$LIB" "$ART/libtt_metal.so"
cat >"$ART/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
USER root
COPY libtt_metal.so /opt/tt-metal/build/lib/libtt_metal.so
USER 1000:1000
EOF
docker build -t "$OUT_IMAGE" "$ART"
docker run --rm --entrypoint bash "$OUT_IMAGE" -c '/opt/tt-venv/bin/python -c "import ttnn; print(\"ttnn import ok\")"'

echo "=== Built $OUT_IMAGE (SWAP_LIVE=$SWAP_LIVE) ==="
if [[ "$SWAP_LIVE" == "1" ]]; then
  bash "$SCRIPT_DIR/gpt_oss_patched_run.sh"
fi
