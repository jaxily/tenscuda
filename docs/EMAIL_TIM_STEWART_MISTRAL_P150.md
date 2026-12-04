# Draft email — Tim Stewart / Tenstorrent (Mistral Small 3.2 on 1×P150)

**To:** Tim Stewart — confirm address before send (likely `tstewart@tenstorrent.com`).  
**From:** Jake Johnson  
**Subject:** Mistral Small 3.2 24B running on a single Blackhole P150 (L1 CB tune)

---

Hi Tim / team,

Quick win from the UpTens / tenscuda lab that felt worth flagging.

We got **Mistral Small 3.2 24B Instruct** (`mistralai/Mistral-Small-3.2-24B-Instruct-2506`) through the tt-metal `ttt_compat` multimodal path on **one** Blackhole **P150** — prefill + decode + vision prompts, demo **PASSED**.

Official bring-up for this dense 24B family is usually multi-chip (T3K / P150×4). On 1×P150 the weights fit DRAM, but stock MLP CB layouts blew L1.

**Result (batch1, notrace, 1×P150)**

| Metric | Value |
|---|---|
| Demo | `simple_vision_demo` `batch1-notrace` **PASSED** (~2m18s wall with `MAX_GEN_LEN=48`) |
| Decode | **~101–104 ms/token** (~9.7 tok/s) |
| Prefill | ~1.7–10.6 s (prompt / image dependent) |
| Quality path | `DecodersPrecision.performance` (BFP4 FF1/FF3) |

It produced coherent vision answers (e.g. describing a textured/pixelated sample image) before we shortened gen length for the clean pass.

**What broke / what we tuned**

1. **3.2 → 3.1 alias** so HF `Mistral-Small-3.2-*` hits the existing TT 3.1 multimodal port (`get_base_model_name` + local HF params / P150 prefill row).
2. **Prefill L1 OOM** (~1.79 MiB CB > 1.57 MiB): stock `matmul_config` `in0_block_w` ~40 for dim=5120 @ 8×4. Forced **`in0_block_w=2`** for Mistral-Small on P150.
3. **Decode L1 clash** after first token (buffer @ 1443584 vs CB region ending @ 1501120 on `[0-0 - 7-9]`): stock `dram_decode_in0_block_w` floored at `per_core_k` (~5). Capped decode **`in0_block_w=1`** for Mistral-Small on P150.

Lab applicators / repro (tenscuda):

- `scripts/apply_mistral_small_32_alias.py`
- `scripts/apply_mistral_p150_l1_tune.py` (`IN0_BLOCK_W=2`, `DECODE_IN0_BLOCK_W=1`)
- `scripts/run_mistral_small_32_p150_probe.sh`
- Log: `results/mistral_small_32_p150_probe_20261204T2127Z.log` (on lab host)

Happy to upstream a minimal `model_config.py` patch (Mistral-Small P150 `in0_block_w` caps + optional 3.2 alias) if useful, or jump on a call.

Best,  
Jake  
https://github.com/jaxily/tenscuda

---

## Numbers note (for us)

~10 tok/s batch-1 is bring-up, not a throughput claim. Value is **dense 24B + vision on 1×P150 at all** after L1 CB surgery. Next levers if TT cares: restore decode `in0` where safe, serve wrapper, dual-P150 once fabric/TP is real.
