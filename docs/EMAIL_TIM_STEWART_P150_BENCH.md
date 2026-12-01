# Draft email — Tim Stewart (P150 benchmarks)

**To:** Tim Stewart — please confirm address (likely `tstewart@tenstorrent.com`; Tenstorrent common format is first-initial + last).  
**From:** Jake Johnson  
**Subject:** P150 Llama-8B: 1508 → 1747 tok/s after a Meta-Llama config miss in tt-metal

---

Hi Tim,

I’ve been running a small community speed lab on one Blackhole P150 (**UpTens**, repo still `jaxily/tenscuda`) focused on maximizing aggregate tokens/s with open-source tt-metal / vLLM-TT — not the CUDA-compat onramp.

**Headline (Llama-3.1-8B, batch-32, same card):**

| Path | Aggregate tok/s | vs ~3 tok/s CPU |
|---|---:|---:|
| Default `performance` (after fix) | **~1508** | ~494× |
| Aggressive BFP4/LOFI (after fix) | **~1747** | ~573× |
| Same aggressive, config-only (before fix) | ~1345 | ~441× |
| Default before fix | ~1106 | ~362× |

**Root cause:** HF id `unsloth/Meta-Llama-3.1-8B-Instruct` made `base_model_name` = `Meta-Llama-3.1-8B`, so every `Llama-3.1-8B` P150 path was skipped (DRAM-sharded matmul readers stayed at 1; prefill chunk table missed → 4K fallback).

**Upstream:** I opened a clean tt-metal PR with the portable fix (Meta→Llama normalize + P150/P100 prefill table + reader alias match):  
→ https://github.com/tenstorrent/tt-metal/pull/67991

**Lab / numbers:** https://github.com/jaxily/tenscuda  
PR into my repo: https://github.com/jaxily/tenscuda/pull/4

Happy to share logs, repro commands, or jump on a call if useful.

Best,  
Jake Johnson  
https://github.com/jaxily

---

## Attach / link
- `results/tt_metal_mw_default_meta_workers4_2026-12-01T1942Z.json` (1508)
- `results/tt_metal_mw_aggressive_meta_workers4_2026-12-01T1942Z.json` (1747)
- `docs/SPEED.md`, `docs/THROUGHPUT_TUNE_PLAN_2026-12-01.md`
