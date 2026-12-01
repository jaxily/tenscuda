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

## Phase 3 — deeper levers (investigated)

On **1×P150**, no cheap win past ~1106 today:

- Demo max batch is **32** (1/2/4/8/16/32); batch-64 needs multi-card DP
- Already on `ModelOptimizations.performance` (BFP4 FF1/FF3)
- Trace 64→128 MiB: flat
- Newer demos (`llama31_8b_qb2`, `llama_3p1_8b_d_p`) need QuietBox / Galaxy meshes — not this host
- Published TT table still **1059.2** @ b32; we are **above** it

Further gains need TT kernel / BW utilization work upstream, or more cards — not config sweeps.

## Phase 4 — showcase freeze

**Lead number:** metal batch-32 **~1106 tok/s** aggregate (34.56 t/s/u) on `c476b57637c`.  
**Serve-shaped:** vLLM-TT offline **~917–935** tok/s.

## Targets

| Milestone | Aggregate | Status |
|---|---:|---|
| M1 reconfirm ≥1079 | **1106** | **hit** |
| M2 ≥1200 | — | **not hit** on 1×P150 with current OSS |
| M3 ≥1500 stretch | — | blocked on BW/kernel / multi-card |
