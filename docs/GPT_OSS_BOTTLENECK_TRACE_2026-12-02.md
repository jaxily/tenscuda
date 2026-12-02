# gpt-oss-20b bottleneck trace — 1×P150 (2026-12-02)

Goal: keep a **reproducible device-trace** of fused_b1 hotspots, list **fixable** levers, and note **cache** wins.

Harness: [`scripts/gpt_oss_fused_b1_bottleneck_trace.py`](../scripts/gpt_oss_fused_b1_bottleneck_trace.py)  
Artifacts:
- Streams: [`results/gpt_oss_fused_b1_bottleneck_2026-12-02T0043Z.json`](../results/gpt_oss_fused_b1_bottleneck_2026-12-02T0043Z.json)
- SDPA + LM-head: [`results/gpt_oss_fused_b1_bottleneck_2026-12-02T0054Z.json`](../results/gpt_oss_fused_b1_bottleneck_2026-12-02T0054Z.json)
- LM prefetch: [`results/gpt_oss_lm_prefetch_2026-12-02T0054Z.json`](../results/gpt_oss_lm_prefetch_2026-12-02T0054Z.json)
- Boundary + router: [`results/gpt_oss_boundary_router_2026-12-02T0056Z.json`](../results/gpt_oss_boundary_router_2026-12-02T0056Z.json)

Method: `ttnn.begin_trace_capture` / `execute_trace` for streams / LM-head / boundary / router; host-sync timing for allocating SDPA decode. 48 reps (streams), median of 7 samples.

## Combined decode budget vs live ~97 tok/s (~10.3 ms/tok)

| Piece | µs / tok | Share of live |
|---|---:|---:|
| Dense+expert **streams** ×24 | **~3,072** | **~30%** |
| **LM head** (full vocab 201088) | **~1,230** | **~12%** |
| **SDPA full** ×12 @ pos≈2k (k=256) | **~651** | **~6%** |
| **SDPA sliding** ×12 (window 128) | **~298** | **~3%** |
| **Boundary** ×48 (TP1 residual+RMSNorm) | **~203** | **~2%** |
| **Router** ×24 | **~139** | **~1%** |
| **Accounted** | **~5,590** | **~54%** |
| Unaccounted (RoPE / KV-update / LM exchange / dispatch / host) | **~4,720** | **~46%** |

Note: live fused path consumer-fuses boundary into the next stream — standalone boundary may partially overlap stream time.

## Stream op ranking (best reader count)

| Op | Best readers | µs | Share of timed streams |
|---|---:|---:|---:|
| **expert_gate_up** | **1** (default 3) | **41.1** | **32%** |
| qkv | 2 (default 2) | 33.7 | 26% |
| o_proj | 2 (default 2) | 29.7 | 23% |
| expert_down | 1≈2 (default 2) | 23.4 | 18% |

## SDPA decode (TP1 64Q/8KV, 8×8 grid)

Sliding window stays flat (~24.7 µs) — stock **k_chunk=128** already best at every pos tested.

Full attention grows with position; stock **k_chunk=256** is best **except** mid-context:

| Pos | Best k_chunk | µs | vs stock 256 |
|---|---:|---:|---:|
| 128 | 256 | 24.0 | — |
| 512 | 256 | 33.2 | — |
| **2048** | **512** | **47.9** | **−11.7%** |
| 4096 | 256 | 64.3 | — |
| 8192 | 256 | 86.6 | 512 ≈ tied / slightly worse |

`GPT_OSS_20B_SDPA_K_FULL=512` is **not** a blanket win (~76 µs/tok only near 2k → **≪5%** end-to-end). Leave stock 256 unless a long-prompt path needs a position-aware schedule.

## LM head

| Config | µs |
|---|---:|
| DecodeTerminal full vocab **201088**, readers=1 | **~1230** |
| LinearStream readers 1 vs 2 | ~1221 vs ~1229 (no win) |
| Prefetch 2 / 4 / 8 / 12 | **flat ~1221** |

LM head is the **#2** timed piece after streams. Reader/prefetch knobs are exhausted; further gains need weight layout / fold / vocab-shard work, not env tweaks.

## Fix candidates from this trace

| Candidate | Evidence | Expected end-to-end |
|---|---|---|
| `GATE_UP_STREAM_READERS=1` | 41.1 vs 42.5 µs (~−3%) | Tiny alone |
| `DOWN_STREAM_READERS=1` | ≈ default 2 | Neutral / tiny |
| Keep `TP1_QKV/OPROJ_READERS=2` | Already best; 3+ hurts badly | Don’t regress |
| `SDPA_K_FULL=512` | −12% full SDPA **only** @~2k | **≪5%**; skip rebuild |
| LM-head readers/prefetch | Flat | No lever |
| Boundary / router | ~2% / ~1% of live | Not the gap |
| Trace **RoPE + paged KV-update + LM candidate exchange** | Explains remaining ~46% | **Highest leverage left** |

### Serve A/B (fused `p150`, warmup 5) — earlier today

Patched image config to make expert readers env-tunable; ran `GATE_UP=1 DOWN=1`:

| Metric | Stock fused (prior) | Trace-fix readers |
|---|---:|---:|
| c=1 unique | **~96.7** | **96.7** |
| c=2 | ~61 | 60.7 |
| c=4 | **EngineCore dead** (prior) | **104.5 alive** |

Artifact: [`results/gpt_oss_phase2_fused_gate1_down1_2026-12-02.json`](../results/gpt_oss_phase2_fused_gate1_down1_2026-12-02.json)  
Patch: [`results/patches/fused_b1_config.py`](../results/patches/fused_b1_config.py)

**No single-user speed win** from reader tweak. Possible **c=4 stability** improvement — reconfirm before claiming.

## Cache / memory checklist (keep warm)

1. **Weight tensorbin cache** (`TT_CACHE_PATH` / `TT_METAL_CACHE`) — cold boot is minutes; leave caches on disk.
2. **Fused decode API warmup (≥5 requests)** — first request ~30 tok/s → steady ~97 after traces hot.
3. **Process-local program/JIT cache** — first compile cold (`JIT cache stats: 0% hits`); don’t bounce the container between benches if measuring decode.
4. **Device traces** — fused path records/replays traces; measuring without warmup understates speed.
5. **LM-head streamed BFP8 copy** — already cached via terminal tensor cache path; keep process alive.
6. **Prefix cache** — document separately; unique-prompt ladders are the honest aggregate story.

## Reproduce

```bash
# stop serve first (card exclusive)
ssh tens 'tt model stop jashansinghTT/gpt-oss-20b-blackhole-fast'

# docker + GPTOSS_TT_CONFIG (omit worker_l1_size — overflows P150 L1)
# mount scripts + results; run:
python3 /scripts/gpt_oss_fused_b1_bottleneck_trace.py \
  --out /results/bottleneck.json \
  --sdpa-positions 128,512,2048,4096 \
  --lm-vocabs 201088 --lm-readers 1,2 --lm-prefetch 2,4,8
```

## Next keep-trying queue

1. Extend harness: **fused QK RoPE**, **paged KV update**, **LM candidate exchange / sampling** (the ~46% gap).
2. Reconfirm fused c=4 stability with `GATE_UP=1` vs stock 3 (A/B twice).
3. Only then patch/rebuild bundle if a ≥5% stream/SDPA/LM win is real.
