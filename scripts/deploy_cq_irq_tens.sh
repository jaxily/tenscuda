#!/usr/bin/env bash
# Run from your Mac to push CQ IRQ lab files to tens (not from on tens).
set -euo pipefail

TENS="${TENS:-tens}"
rsync -az /Users/jakejohnson/tt-smi-work/tt-kmd/ "${TENS}:~/tt-kmd-lab/"
rsync -az /Users/jakejohnson/Developer/tenscuda/scripts/cq_msi_spike.c \
  /Users/jakejohnson/Developer/tenscuda/scripts/run_cq_irq_bench.sh \
  /Users/jakejohnson/Developer/tenscuda/scripts/serve_llama_18080_irq_test.sh \
  /Users/jakejohnson/Developer/tenscuda/scripts/install_tt_metal_so_tens.sh \
  "${TENS}:~/cq-irq-lab/"

FILES=(
  tt_metal/impl/dispatch/cq_irq_wait.cpp
  tt_metal/impl/dispatch/cq_irq_wait.hpp
  tt_metal/impl/dispatch/cq_backing.cpp
  tt_metal/impl/dispatch/cq_backing.hpp
  tt_metal/impl/dispatch/command_queue_common.hpp
  tt_metal/impl/dispatch/kernel_config/dispatch.hpp
  tt_metal/impl/dispatch/kernel_config/dispatch.cpp
  tt_metal/impl/dispatch/kernels/cq_dispatch.cpp
  tt_metal/impl/sources.cmake
)
for f in "${FILES[@]}"; do
  rsync -az "/private/tmp/tt-metal-cq-wait-pr/$f" "${TENS}:~/tt-metal/$f"
done

echo "Pushed to tens. SSH in and run: bash ~/cq-irq-lab/on_tens.sh"