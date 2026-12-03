#!/usr/bin/env bash
# From Mac: push build scripts to tens and run image build (long; ~30–90 min if cmake cold).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${TENS_SSH:-tens}"
DEST="${TENS_LAB:-cq-irq-lab}"

rsync -az \
  "$REPO/scripts/build_gpt_oss_docker_cq_sleep50_tens.sh" \
  "$REPO/scripts/gpt_oss_docker_cq_sleep50_tens.sh" \
  "$REPO/scripts/_apply_cq_wait_sleep_patch.py" \
  "$REPO/results/cpuheat_2026-12-02/cq_wait_sleep.patch" \
  "$REMOTE:~/$DEST/"

ssh "$REMOTE" "chmod +x ~/$DEST/build_gpt_oss_docker_cq_sleep50_tens.sh ~/$DEST/gpt_oss_docker_cq_sleep50_tens.sh ~/$DEST/_apply_cq_wait_sleep_patch.py"
ssh "$REMOTE" "PATCH=~/$DEST/cq_wait_sleep.patch SCRIPT_DIR=~/$DEST nohup bash ~/$DEST/build_gpt_oss_docker_cq_sleep50_tens.sh > /tmp/build_cqsleep50.log 2>&1 & echo \"PID=\$! log=/tmp/build_cqsleep50.log\""