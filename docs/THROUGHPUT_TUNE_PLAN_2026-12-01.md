# Llama-8B P150 throughput tune — 2026-12-01

Goal: push past ~1079 aggregate tok/s on 1× Blackhole P150 via native tt-metal / vLLM-TT.

## Phase 0 — baseline (done)

| Path | Aggregate | Notes |
|---|---:|---|
| tt-metal `ttt_compat` b32 | **1099.53** | 34.36 t/s/u, TTFT 12.92 ms · SHA `4147e3762cc` |
| vLLM-TT offline b32 | **918.78** (peak gen **936.8**) | plugin `f6fe76b` |

Artifacts: `results/tt_metal_b32_speed_2026-12-01T1759Z.json`,
`results/vllm_offline_b32_speed_2026-12-01T1804.json`,
`results/showcase_2026-12-01T1804Z.json`.

Already **~+2%** vs Nov 23 (1079) and **above** published TT table (1059.2).

## Phase 1 — config knobs (done)

`scripts/vllm_offline_tune.sh`:

| Tag | tqdm out | peak gen |
|---|---:|---:|
| b32_t64 | 916.3 | 934.0 |
| b32_t128 | 916.28 | 934.4 |

**No meaningful gain** from larger `trace_region_size` on this workload.

## Phase 2 — stack update (done)

- Fast-forward `tt-metal` `4147e3762cc` → **`c476b57637c`** (466 commits); `build_metal.sh` **BUILD_RC=0**
- Tag retained: `baseline-p150-1099`
- `vllm-tt-plugin` `f6fe76b` → **`557c89f`** (vLLM **0.33.0**)

| Path | Aggregate after update |
|---|---:|
| tt-metal b32 | **1105.77** (+0.6% vs Phase 0) |
| vLLM-TT offline | **917.47** (peak gen **934.9**) |

Artifacts: `results/tt_metal_b32_speed_2026-12-01T1825Z_postupdate.json`,
`results/showcase_2026-12-01T1825Z.json`.

## Phase 3 — aggressive decoder config (done)

Custom `--decoder_config_file` with **BFP4** on FF1/FF3/FF2/WQKV/WO, **BFP8** KV, **LOFI** matmuls:

| Config | Aggregate | t/s/u | Δ vs default |
|---|---:|---:|---:|
| Default `performance` | 1105.77 | 34.56 | — |
| **Aggressive BFP4/LOFI** | **1346.05** | **42.06** | **+240 (+22%)** |

Artifact: `results/tt_metal_b32_aggressive_2026-12-01T1835Z.json`  
Config: `results/configs/aggressive_bfp4_decoder.json`  

Token accuracy (`ci-token-matching` vs HF reference):

| Config | Top1 | Top5 | Aggregate |
|---|---:|---:|---:|
| Default `performance` | **91.0%** | **98.0%** | 1106 |
| Aggressive BFP4/LOFI | **85.4%** | **96.6%** | **1346** |

Δ ≈ **−5.6 pp top1** / −1.4 pp top5 for **+22%** speed. Artifact: `results/tt_metal_token_acc_ab_2026-12-01T1905Z.json`.

## Phase 4 — showcase freeze + decoder sweep

One-command peak: `bash scripts/run_tt_speed_showcase.sh --aggressive --skip-offline`  
Sweep: `bash scripts/run_metal_decoder_sweep.sh`

Decoder sweep (`results/tt_metal_decoder_sweep_2026-12-01T1907Z.json`):

| Config | Aggregate | Top1 | Top5 |
|---|---:|---:|---:|
| default `performance` | 1108 | **91.0%** | 98.0% |
| mlp_bfp4_lofi | 1105 | 90.2% | 98.4% |
| weights_bfp4_hifi_attn | 1234 | 86.0% | 96.4% |
| **aggressive_bfp4_lofi** | **1345** | **85.4%** | 96.6% |
| aggressive_bfp4_kv | 1374 | **62.0%** | 80.2% |

**Lead showcase:** aggressive_bfp4_lofi (~1345, top1 85.4%).  
**Do not ship** BFP4 KV — accuracy cliff.

## Phase 5 — source/kernel push (done) → **1747 / 1508**

Engineer findings on single P150:

1. **HF name bug (biggest win):** `unsloth/Meta-Llama-3.1-8B-Instruct` → base `Meta-Llama-3.1-8B`, so every `Llama-3.1-8B` P150 special-case was skipped (DRAM readers stayed at 1, prefill chunk fell back to 4×1024).
2. **Prefill table:** no `P150` entry → chunk 4096; patched to 64 → **65536**.
3. **DRAM readers:** unlock + raise to **3** (HW fatal if >3).
4. **DRAM prefetcher:** L1 gate was false at ring=16; unlocking ring=64 enables Prefetcher but matmul `num_to_coregrid(64)` ≠ custom sender/receiver map → global-CB fatal. **Not shippable on 1-chip yet.**

| Config | Pre-patch | **Post-patch** | Δ |
|---|---:|---:|---:|
| Aggressive BFP4/LOFI | 1345 | **1747** | **+402 (+30%)** |
| Default `performance` | 1106 | **1508** | **+402 (+36%)** |

Artifacts: `results/tt_metal_mw_aggressive_meta_workers4_2026-12-01T1942Z.json`,
`results/tt_metal_mw_default_meta_workers4_2026-12-01T1942Z.json`.  
Reapply: `TT_METAL_HOME=~/tt-metal python scripts/apply_tt_metal_p150_patches.py`.

## Phase 5b — factorial email checks (done)

`bash scripts/run_llama_p150_check_matrix.sh` on **tens** (2026-12-01T2153Z):

| Layer | default agg | aggressive agg |
|---|---:|---:|
| stock (root cause) | **1103** | **1344** |
| Meta→Llama only | **1509** | — |
| + P150 prefill 64K | 1505 | — |
| full (+ DRAM 3→2) | 1505 | **1748** |

See [LLAMA_P150_CHECK_MATRIX_2026-12-01.md](LLAMA_P150_CHECK_MATRIX_2026-12-01.md).

## Targets

| Milestone | Aggregate | Status |
|---|---:|---|
| M1 reconfirm ≥1079 | **1106** | **hit** |
| M2 ≥1200 | **1345** | **hit** (aggressive quant, top1 85.4%) |
| M3 ≥1500 stretch | **1508** default / **1747** aggressive | **hit** (source patches; default keeps quality path) |
