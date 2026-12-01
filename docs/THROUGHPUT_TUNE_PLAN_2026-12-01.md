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

## Phase 4 — showcase freeze

| Claim | Number | Notes |
|---|---:|---|
| **Tuned peak (lead)** | **~1346 tok/s** | aggressive decoder config |
| Default metal `performance` | ~1106 tok/s | stock TT path |
| vLLM-TT offline | ~917–935 tok/s | serve-shaped |

## Targets

| Milestone | Aggregate | Status |
|---|---:|---|
| M1 reconfirm ≥1079 | **1106** | **hit** |
| M2 ≥1200 | **1346** | **hit** (aggressive quant) |
| M3 ≥1500 stretch | — | still open; needs more BW/kernel headroom |
