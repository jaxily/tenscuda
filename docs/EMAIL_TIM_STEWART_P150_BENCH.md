# Draft email — Tim Stewart / Tenstorrent (P150 benchmarks)

**To:** Tim Stewart — confirm address before send (likely `tstewart@tenstorrent.com`).  
**From:** Jake Johnson  
**Subject:** P150 Llama-8B: ~1.5× lift from a ~1100 baseline — 1508 / 1747 tok/s

---

Hi team,

Sharing a big find from the UpTens / tenscuda speed lab on one Blackhole **P150**.

**Baseline first:** Llama-3.1-8B, batch-32, default `performance` was already a solid **~1100 aggregate tok/s** (~1106 after the Dec 1 stack refresh; Nov 23 was ~1079).

From that floor, we landed roughly a **~1.5× throughput gain** on the same card — peaking at **~1747 tok/s** (~1.6× vs baseline) with aggressive BFP4/LOFI, and **~1508 tok/s** (~1.4×) on the default quality path.

| Path | Aggregate tok/s | vs ~1100 baseline |
|---|---:|---:|
| Aggressive BFP4/LOFI **after fix** | **~1747** | **~1.6×** |
| Default `performance` **after fix** | **~1508** | **~1.4×** |
| Aggressive, config-only (before fix) | ~1345 | ~1.2× |
| **Default before fix (baseline)** | **~1106** | **1.0×** |

**What we did**

1. **Root cause (the big one):** Loading `unsloth/Meta-Llama-3.1-8B-Instruct` set `base_model_name` = `Meta-Llama-3.1-8B`, so every `Llama-3.1-8B` P150 special-case was skipped. DRAM-sharded matmul stayed at **1 reader** (instead of trying 3/2), and the prefill chunk table missed P150 → **4K fallback** instead of **64K**.

2. **Patch:** Normalize `Meta-Llama-*` → `Llama-*`, add P150/P100 prefill-chunk entries, and allow DRAM matmul workers to try **3 then 2** readers. Lab applicator: `scripts/apply_tt_metal_p150_patches.py`. Upstream PR: https://github.com/tenstorrent/tt-metal/pull/67991

3. **Secondary lever:** Aggressive decoder config (BFP4 on FF/WQKV/WO, BFP8 KV, LOFI matmuls) got us ~1106 → ~1346 *before* the name fix, at a known accuracy tradeoff (~91% → ~85% top1). After the patch, that same preset lands at **~1747**.

**Takeaway:** This wasn’t a soft baseline or a brand-new stack — we were already at **~1100**, and a HF naming miss was silently leaving P150 optimizations on the table. Fixing that alone moved default **~1100 → ~1508**; stacking aggressive quant takes the lab peak to **~1747**, about **1.5×** the starting line.

Happy to share repro commands, result JSONs, or jump on a call.

Best,  
Jake  
https://github.com/jaxily/tenscuda

---

## Numbers note (for us)
Marketing line **~1.5×** is fair: **1747 / 1106 ≈ 1.58×** on aggressive; default is closer to **~1.4×** (1508 / 1106).

## Attach / link
- `results/tt_metal_mw_default_meta_workers4_2026-12-01T1942Z.json` (1508)
- `results/tt_metal_mw_aggressive_meta_workers4_2026-12-01T1942Z.json` (1747)
- https://github.com/tenstorrent/tt-metal/pull/67991
- https://github.com/jaxily/tenscuda/pull/4
