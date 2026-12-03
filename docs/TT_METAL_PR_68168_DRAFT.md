# Draft for tenstorrent/tt-metal #68168 (do not post until Jake says)

PR: https://github.com/tenstorrent/tt-metal/pull/68168
Status as of 3 Dec 2026, 1:42 PM PT: **open**, mergeable_state **behind**, 1 commit, opt-in sleep (unset/0 = historical busy-wait). Head `jaxily:fix/cq-wait-sleep-us`. No comments yet. Reviewers: tt-aho, tt-asaigal.

Current `tenstorrent/tt-metal` main (`f43a3577d30`) no longer has `loop_and_wait_with_timeout` in `system_memory_manager.cpp` — that file is now a thin `CqBacking` wrapper. The untimed busy-wait still lives in `tt_metal/impl/dispatch/cq_backing.cpp` (the `else` branch has no yield or sleep).

Prepared (not opened, not commented, not pushed to the tenstorrent org):

- Branch on Jake's fork: `jaxily/tt-metal` `fix/cq-wait-sleep-us-default-on`, rebased onto current upstream main.
- Lab patch for the older gpt-oss image path (tt-metal `ee5703cefab`, wait loop still in `system_memory_manager.cpp`): `results/gpt-oss-cqsleep-2026-12-03/system_memory_manager_untimed_sleep.patch`

## Suggested PR body / follow-up comment

Host completion/fetch-queue wait (`loop_and_wait_with_timeout`) busy-waits when operation timeout is unset, which is the common vLLM-TT path, and pegs about two EngineCore threads.

This update rebases onto current main. The wait loop is now in `cq_backing.cpp` (`system_memory_manager.cpp` is a wrapper). The sleep backoff covers **both** the timed and untimed branches.

Default-on, opt-out (what we measured): if `TT_METAL_CQ_WAIT_SLEEP_US` is unset, spin 128 polls then sleep 50µs. Set it to `0` for the old yield / busy-wait. Optional `TT_METAL_CQ_WAIT_SPIN` changes the spin budget.

Measured on Blackhole P150, vLLM 0.33 + vllm-tt-plugin:

| Workload | Metric | Baseline | sleep50 |
| --- | --- | ---: | ---: |
| Llama-3.1-8B, light load | EngineCore CPU | ~157% | ~74% (−53%) |
| Llama-3.1-8B, light load | tok/s mean | ~49.4 | ~49.6 (flat) |
| gpt-oss-20b, c=2, 10 × 512 tokens | EngineCore CPU, median | 296.9% | 209.9% (−29%, about 0.9 core) |
| gpt-oss-20b, c=2, 10 × 512 tokens | aggregate tok/s | 64.49 | 64.43 (flat) |
| gpt-oss-20b, c=2, 10 × 512 tokens | k10temp, median | 95.4°C | 91.6°C (about 4°C cooler) |

Do not use `TT_METAL_CQ_WAIT_MODE=irq`. That path hangs in warmup.

The remaining ~2 cores on gpt-oss under c=2 were not fully identified (py-spy could not dump the container EngineCore, perf is blocked). tok/s stayed flat, so this is still a net win for host heat.
