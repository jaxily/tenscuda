#!/usr/bin/env bash
# On tens: recreate gpt-oss :20000 container with CQ sleep50 + host libtt_metal.so mount.
set -euo pipefail

OLD="${OLD_CONTAINER:-tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc}"
NEW="${NEW_CONTAINER:-$OLD}"
HOST_SO="${HOST_SO:-$HOME/tt-metal/build_Release/lib/libtt_metal.so}"
MOUNT_SO="${MOUNT_SO:-0}"
SLEEP_US="${TT_METAL_CQ_WAIT_SLEEP_US:-50}"
# Set DOCKER_IMAGE to retag recreate onto a new image (e.g. …-dp-cqsleep50).
DOCKER_IMAGE="${DOCKER_IMAGE:-}"

REFERENCE="${REFERENCE_CONTAINER:-}"
if ! docker inspect "$OLD" &>/dev/null; then
  if [[ -z "$REFERENCE" ]] || ! docker inspect "$REFERENCE" &>/dev/null; then
    if [[ -f /tmp/docker_run_cq_sleep50.lastgood.sh ]]; then
      echo "Using /tmp/docker_run_cq_sleep50.lastgood.sh (no $OLD to inspect)"
      docker rm -f "$NEW" 2>/dev/null || true
      bash /tmp/docker_run_cq_sleep50.lastgood.sh
      exit 0
    fi
    echo "missing container $OLD (set REFERENCE_CONTAINER or save lastgood script)" >&2
    exit 1
  fi
  OLD="$REFERENCE"
fi

echo "=== Recreate $NEW with TT_METAL_CQ_WAIT_SLEEP_US=$SLEEP_US ==="
python3 - "$OLD" "$NEW" "$HOST_SO" "$SLEEP_US" "$MOUNT_SO" "${DOCKER_IMAGE}" <<'PY'
import json, subprocess, sys, shlex

old, new, host_so, sleep_us, mount_so, docker_image = sys.argv[1:7]
mount_so = mount_so == "1"
raw = subprocess.check_output(["docker", "inspect", old], text=True)
c = json.loads(raw)[0]
cfg, host = c["Config"], c["HostConfig"]

env = [e for e in (cfg.get("Env") or []) if not e.startswith("TT_METAL_CQ_WAIT")]
env.append(f"TT_METAL_CQ_WAIT_SLEEP_US={sleep_us}")

binds = list(host.get("Binds") or [])
if mount_so:
    so_mount = f"{host_so}:/opt/tt-metal/build/lib/libtt_metal.so:ro"
    binds = [b for b in binds if "libtt_metal.so" not in b]
    binds.append(so_mount)

args = ["docker", "run", "-d", "--name", new]
user = cfg.get("User")
if user:
    args += ["-u", user]
if host.get("Privileged"):
    args.append("--privileged")
ipc = host.get("IpcMode")
if ipc:
    args += ["--ipc", ipc]
net = host.get("NetworkMode")
if net:
    args += ["--network", net]
for e in env:
    args += ["-e", e]
for b in binds:
    args += ["-v", b]
for cp, bindings in (host.get("PortBindings") or {}).items():
    container_port = cp.split("/")[0]
    for b in bindings:
        hp = b.get("HostPort", "")
        hip = b.get("HostIp", "")
        if hip:
            args += ["-p", f"{hip}:{hp}:{container_port}"]
        else:
            args += ["-p", f"{hp}:{container_port}"]
for d in host.get("Devices") or []:
    args += ["--device", f"{d['PathOnHost']}:{d['PathInContainer']}"]
for so in host.get("SecurityOpt") or []:
    args += ["--security-opt", so]
shm = host.get("ShmSize")
if shm:
    args += ["--shm-size", str(shm)]
rp = (host.get("RestartPolicy") or {}).get("Name")
if rp and rp != "no":
    args += ["--restart", rp]
args += [docker_image or cfg["Image"]]
args += cfg.get("Cmd") or []
print("RUN:", " ".join(shlex.quote(a) for a in args))
run_sh = "#!/bin/bash\n" + " ".join(shlex.quote(a) for a in args) + "\n"
open("/tmp/docker_run_cq_sleep50.sh", "w").write(run_sh)
if not mount_so:
    open("/tmp/docker_run_cq_sleep50.lastgood.sh", "w").write(run_sh)
PY

docker stop "$OLD" 2>/dev/null || true
docker rm -f "$NEW" 2>/dev/null || true
chmod +x /tmp/docker_run_cq_sleep50.sh
bash /tmp/docker_run_cq_sleep50.sh

echo "=== Wait for :20000 health ==="
for i in $(seq 1 120); do
  if curl -sf -m 3 http://127.0.0.1:20000/health >/dev/null; then
    echo "OK health after ${i}x5s"
    docker exec "$NEW" printenv TT_METAL_CQ_WAIT_SLEEP_US
    exit 0
  fi
  sleep 5
done
echo "TIMEOUT — check: docker logs $NEW | tail -40" >&2
exit 1