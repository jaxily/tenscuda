#!/bin/bash
# Restore the original gpt-oss container on card 1 :20000
set -u
LIVE=tt-model-gpt-oss-20b-blackhole-fast-p150-throughput-nopc
docker rm -f ${LIVE}-cqsleep 2>/dev/null
docker start $LIVE
for i in $(seq 1 120); do
  if curl -sf -m 3 http://127.0.0.1:20000/v1/models >/dev/null; then
    echo "stock :20000 up after $((i*5))s"
    exit 0
  fi
  sleep 5
done
echo "stock :20000 NOT up after 600s" >&2
docker logs --tail 30 "$LIVE" >&2
exit 1
