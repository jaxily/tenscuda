# gpt-oss-20b full optimization scrub — `tens` 2026-12-01

**Index:** [GPT_OSS.md](GPT_OSS.md) · **Live recipe:** see [Recommended live settings](#recommended-live-settings)

Automated sweep: `python3 scripts/gpt_oss_full_optimize.py` (on `tens`, ~1 hour, stops/starts serve per experiment).  
Matrix: [results/gpt_oss_opt_matrix_2026-12-01T2222Z.json](../results/gpt_oss_opt_matrix_2026-12-01T2222Z.json)  
Ladders: `results/gpt_oss_opt_<tag>_*.json` (per experiment).

### Scope

**Serve path only:** tt-model profiles (`p150`, `p150-throughput`), vLLM CLI passthrough (`tt serve … -- …`), docker env overrides (fused B1 hybrids).  
**Out of scope:** Llama patches, `ttt_compat` pytest, `models/demos/gpt_oss/` source edits (Phase 2 — see [GPT_OSS_TUNE_PLAN](GPT_OSS_TUNE_PLAN_2026-12-01.md)).

### Method

- Model: `openai/gpt-oss-20b` @ bundle `jashansinghTT/gpt-oss-20b-blackhole-fast`
- Bench: [`gpt_oss_throughput_ladder.py`](../scripts/gpt_oss_throughput_ladder.py), **unique prompts**, `max_tokens=128`, unless noted
- Metric: completion tok/s from OpenAI `usage` (includes Harmony reasoning tokens in the completion count)
- Card: single P150; gpt-oss stopped before any Llama metal work elsewhere in the lab

### Chronology (same day)

1. [GPT_OSS_20B_SPEED_2026-12-01](GPT_OSS_20B_SPEED_2026-12-01.md) — initial ladder
2. [Profile sweep](../scripts/gpt_oss_profile_sweep.sh) — fused warmup, throughput confirmation
3. **This scrub** — eight experiments, matrix JSON `2026-12-01T2222Z`
4. Serve left on **winner** (`p150-throughput` + `16384` batched tokens)

## Honest unique-prompt (`max_tokens=128`)

| Experiment | c=32 aggregate | c=1 user | Notes |
|---|---:|---:|---|
| **tp_batched_16k** (winner) | **571.3** | 45.6 | `p150-throughput` + `--max-num-batched-tokens 16384` |
| tp_std | 565.2 | 45.6 | stock throughput profile |
| hybrid_fused_env | 571.0 | 45.6 | FUSED_B1=1 on throughput profile — **no real win** |
| hybrid_fused_balanced_nd | 531.2 | **96.8** | fused-like **single user** on throughput scheduler — **hurts** high-c |
| tp_batched_65k | 564.6 | 45.6 | worse than 16k here |
| tp_maxseqs_24 | 278.9 @ c=24 | 45.6 | lowering max-seq **regresses** |

## Single-user / fused path

| Experiment | c=1 user | c=4 aggregate |
|---|---:|---:|
| **fused `p150`** + 5× warmup | **96.7** | 103 |

## Prefix-cache (not comparable to unique ladder)

| Experiment | c=32 aggregate |
|---|---:|
| tp_cached_c32 (shared prompt) | **854** |

## Recommended live settings

**Multi-tenant / max honest aggregate**

```bash
export PATH="$HOME/.local/bin:$PATH"
tt serve jashansinghTT/gpt-oss-20b-blackhole-fast \
  --profile p150-throughput --device p150 -- \
  --max-num-batched-tokens 16384
```

**Interactive single user (~97 tok/s)**

```bash
tt serve jashansinghTT/gpt-oss-20b-blackhole-fast --profile p150 --device p150
# benchmark with --warmup 5 on scripts/gpt_oss_throughput_ladder.py
```

Do **not** enable fused B1 + balanced ND on throughput for aggregate — it trades ~30 tok/s @ c=32 for ~2× c=1.

## What did *not* move the needle

- Llama `apply_tt_metal_p150_patches.py` (different stack).
- Docker env hybrids without vLLM profile rewrite (~±1% aggregate).
- `max-num-batched-tokens 65536` vs profile default on this host.
- Reducing `max-num-seqs` below 32.

## Next for **M3 ≥650** unique aggregate

Needs **Phase 2** from [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md): `models/demos/gpt_oss/` / bundle image changes (MoE fused decode, expert layout), not more profile permutations alone.