# gpt-oss-20b Phase 2 — MoE reform insights (`tens`, 2026-12-01)

Goal: squeeze **metal/MoE** wins toward **M3 ≥650** unique aggregate @ c=32 before chasing Qwen mid-size MoE.

Phase 0–1 (serve profiles / vLLM knobs) ceiling: **~571** unique @ c=32.  
This note is the **architecture map** for what actually moves next on **1× P150**.

## Reform insight 1 — two different “fused” stacks

| Tree | Mesh envelope | Role on our box |
|---|---|---|
| `models/demos/gpt_oss/tt/fused_decode/` | **Blackhole 1×4, TP=4 only** | QuietBox / 4-chip fused decode + dense MoE @ 32 tok/device |
| `models/autoports/openai_gpt_oss_20b/tt/fused_b1/` | **1×1 TP1**, 1×2 (opt-in), 1×4 | **Live tt-model path** on single P150 |

Llama-style patches on `demos/gpt_oss` do **not** drive the container you are serving.  
Live code lives under **`/opt/tt-metal/models/autoports/openai_gpt_oss_20b/`** inside the fast image.

## Reform insight 2 — TP1 fused needs a specific expert DRAM layout

`fused_b1_supported()` on **1×1** requires:

- `GPT_OSS_20B_FUSED_B1=1`
- `GPT_OSS_20B_FUSED_B1_TP1=1` (default)
- `GPT_OSS_20B_TP1_ND_EXPERTS=balanced` (not `0` / interleaved, not only `padded`)

Defaults for the fast path (`contract.FAST_PATH_ENV`) are fused-on + **balanced ND**.

### What Phase 1 profiles actually set

| Profile | `FUSED_B1` | `TP1_ND_EXPERTS` | Effect |
|---|---|---|---|
| `p150` (fused) | **1** | **balanced** | ~**97** tok/s/user after warmup; dies ~c=4 |
| `p150-throughput` | **0** | **0** (interleaved) | ~**46** c=1 / ~**560–571** c=32 unique |

Phase 1 hybrid that set `FUSED_B1=1` **without** balanced ND cannot enter the TP1 fused bucket.  
Hybrid that set fused + balanced on the throughput scheduler traded aggregate for single-user (~531 @ c=32, ~97 @ c=1).

## Reform insight 3 — ND expert layout is a prefill/batched lever, not only fused

Autoport comment (ND-sharded TP1 experts):

> measured **1.6–2.4×** faster than the interleaved layout at prefill shapes  
> (`sparse_matmul` via TensorAccessor on the same ND tensor the fused path streams)

Live **throughput** serve today runs **`TP1_ND_EXPERTS=0`** (interleaved).  
That is the first Phase-2 A/B that is *not* “turn fused on”:

1. Keep `p150-throughput` / `FUSED_B1=0` (stay multi-tenant safe)
2. Set `GPT_OSS_20B_TP1_ND_EXPERTS=balanced`
3. Rebench unique ladder (expect weight-cache rebuild / cold start)

If unique c=32 moves toward **650**, we found a MoE DRAM-layout win without accepting fused’s concurrency cliff.

## Reform insight 4 — MoE “active params” ≠ free speed

On P150, cost is dominated by:

1. **Expert weight layout** (interleaved vs ND balanced/padded)
2. **Decode graph** (batched throughput experts vs fused_b1 single-user stream)
3. **Prefill** (wide SDPA grid, routed vs dense experts, SwiGLU fold)
4. **Scheduler** (`max_num_batched_tokens`, chunked prefill decode steps)

Sparse activation helps, but **layout + graph selection** decide whether you get ~46 or ~97 user tok/s, and whether c=32 survives.

## Live container flags (throughput image, scouted)

```
TT_MODEL_PROFILE=p150-throughput
GPT_OSS_20B_FUSED_B1=0
GPT_OSS_20B_TP1_ND_EXPERTS=0
GPT_OSS_20B_EXPERT_GEOMETRY=optimized
GPT_OSS_20B_FOLD_SWIGLU_CLAMPS=1
GPT_OSS_20B_PREFILL_WIDE_GRID=1
```

Already-on knobs (`optimized` geometry, fold SwiGLU, prefill wide grid) are **not** the next A/B unless we prove a regression vs baseline.

## Phase 2 experiment queue (before Qwen)

| # | Lever | Hypothesis | Risk |
|---|---|---|---|
| **A** | `TP1_ND_EXPERTS=balanced` on throughput (`FUSED_B1=0`) | Prefill/batched MoE up; unique c=32 toward M3 | Cache rebuild; possible memory pressure |
| B | `TP1_ND_EXPERTS=padded` on throughput | Alternate ND packing | May not help fused; intermediate pads to 3072 |
| C | `EXPERT_GEOMETRY=baseline` vs `optimized` | Confirm optimized still wins on this image | Restart cost |
| D | Metal offline `prefill_ttft*` / device-perf on autoport | Isolate MoE kernel time vs serve tax | Must stop serve (card exclusive) |
| E | Upstream/bundle: fused_b1 multi-user on **1×1** | Remove fused vs throughput fork | Hard; multirow is documented for **P150×4** |

### Experiment A — result (2026-12-01)

Manual docker run (profile hardcodes `TP1_ND=0`; host env cannot override `tt serve`):

- `p150-throughput` + `FUSED_B1=0` + **`TP1_ND_EXPERTS=balanced`** + `--max-num-batched-tokens 16384`
- Unique ladder: [results/gpt_oss_phase2_ndbal_throughput_2026-12-01T2359Z.json](../results/gpt_oss_phase2_ndbal_throughput_2026-12-01T2359Z.json)

| c | ND balanced aggregate | Phase-1 winner (~571 @ c=32) |
|---:|---:|---|
| 1 | 44.8 | ~45.6 |
| 4 | 100.1 | ~110 |
| 8 | 174.0 | ~185–189 |
| 16 | 246.0 | ~256–261 |
| **32** | **545.5** | **~571** |

**Verdict:** balanced ND **without** fused does **not** raise honest aggregate on this image — ~**−4.5%** @ c=32 vs interleaved throughput. The 1.6–2.4× prefill note likely needs the fused/streaming consumer path, not throughput experts alone. Live serve restored to stock throughput + 16k batched tokens.

### Offline / kernel harness (2026-12-02)

| Run | Stack | Result |
|---|---|---|
| `text_demo` `blackhole-1x1-prefill_128` | host `demos/gpt_oss` | **PASSED** — decode **~28.4 tok/s**, TTFT **~630 ms** ([log](../results/gpt_oss_metal_1x1_prefill128_2026-12-02T0018Z.log)) |
| Vendor `prefill_ttft` | frozen **1×4 only** | **N/A** on 1×P150 |
| `fused_b1.check_tp1_linear` in fast image | **autoport** TP1 | **ok** — microbench JSON ([results/gpt_oss_check_tp1_linear.json](../results/gpt_oss_check_tp1_linear.json)) |

**Reform insight:** host `demos/gpt_oss` 1×1 (~28 tok/s) is **not** the live serve graph (~97 fused / ~46–571 throughput). Kernel work must target **`autoports/.../fused_b1`**, not the QuietBox demo tree.

**TP1 linear microbench (best of sweep):**

| Op | Best readers | Time | Bandwidth |
|---|---:|---:|---:|
| QKV stream | **2** | **~33.7 µs** | **~470 GB/s** |
| o_proj stream | **2** | **~29.8 µs** | **~453 GB/s** |

More readers (3–6) often **slower** here — dense projections look DRAM-bound; raising readers is not a free win (same lesson as Llama DRAM-reader sweeps).

**Bottleneck trace + cache notes:** [GPT_OSS_BOTTLENECK_TRACE_2026-12-02.md](GPT_OSS_BOTTLENECK_TRACE_2026-12-02.md) (`scripts/gpt_oss_fused_b1_bottleneck_trace.py`). Accounted ~54% of fused ~97 tok/s: streams ~30%, **LM head ~12%** (full vocab ~1230 µs), SDPA ~9%, boundary/router ~3%. No ≥5% env win (LM readers/prefetch flat; `SDPA_K_FULL=512` only helps @~2k). Gap left: RoPE / KV-update / LM exchange.

**Non-goals:** Llama `Meta→Llama` patches; Qwen bring-up until A–C land.

## Targets

| Milestone | Metric | Status |
|---|---|---|
| M3 | ≥650 unique aggregate @ c=32 | **open** — needs A (or metal) |
| M1 | fused c=1 ≥90 | **hit** (~97) on `p150` |
| M2 | throughput c=32 ≥560 | **hit** (~571 with 16k batched tokens) |

## References

- Plan: [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md)
- Phase 1 scrub: [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md)
- Speed: [GPT_OSS_20B_SPEED_2026-12-01.md](GPT_OSS_20B_SPEED_2026-12-01.md)
