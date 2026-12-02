# GPT-OSS-20B on one P150 — lab index

**Model:** `openai/gpt-oss-20b` via bundle `jashansinghTT/gpt-oss-20b-blackhole-fast`  
**Host:** `tens` · **API:** `http://127.0.0.1:20000/v1` · **Stack:** tt-model fast image + vLLM 0.26.0.dev4

This is **not** the Llama-8B `ttt_compat` path — no `Meta-Llama` patch, no `apply_tt_metal_p150_patches.py`. Tuning is **serve profiles**, vLLM flags, and (future) `models/demos/gpt_oss/` source.

## Headlines (2026-12-01)

| Workload | Best config | Throughput | Doc / JSON |
|---|---|---:|---|
| **Multi-user (unique prompts)** | `p150-throughput` + `--max-num-batched-tokens 16384` | **571 tok/s @ c=32** | [GPT_OSS_OPT_SCRUB](GPT_OSS_OPT_SCRUB_2026-12-01.md) · [matrix JSON](../results/gpt_oss_opt_matrix_2026-12-01T2222Z.json) |
| **Single user (interactive)** | `p150` fused + 5× API warmup | **~97 tok/s** | [GPT_OSS_20B_SPEED](GPT_OSS_20B_SPEED_2026-12-01.md) |
| **Prefix-cache (shared prompt)** | `p150-throughput`, `--shared-prompt` | **~854 @ c=32** | scrub matrix `tp_cached_c32` |

vs **Llama-8B metal** on the same card: **~1508 default / ~1748 aggressive** aggregate (see [SPEED.md](SPEED.md), [LLAMA_P150_CHECK_MATRIX](LLAMA_P150_CHECK_MATRIX_2026-12-01.md)).

## Reproduce (card host)

```bash
export PATH="$HOME/.local/bin:$PATH"

# Recommended production serve (aggregate)
tt serve jashansinghTT/gpt-oss-20b-blackhole-fast \
  --profile p150-throughput --device p150 -- \
  --max-num-batched-tokens 16384

# Bench (unique prompts)
cd ~/tenscuda
python3 scripts/gpt_oss_throughput_ladder.py --levels 1,8,32 --max-tokens 128 --warmup 2

# Full optimization scrub (stops/restarts serve many times — ~1h)
python3 scripts/gpt_oss_full_optimize.py
```

Stop: `tt model stop jashansinghTT/gpt-oss-20b-blackhole-fast`

## Scripts

| Script | Purpose |
|---|---|
| [`gpt_oss_throughput_ladder.py`](../scripts/gpt_oss_throughput_ladder.py) | OpenAI `/v1/chat/completions` ladder; honest unique prompts by default |
| [`gpt_oss_profile_sweep.sh`](../scripts/gpt_oss_profile_sweep.sh) | `p150` vs `p150-throughput` + warmup variants |
| [`gpt_oss_full_optimize.py`](../scripts/gpt_oss_full_optimize.py) | Eight-way serve matrix (profiles, vLLM flags, docker env hybrids) |
| [`gpt_oss_concurrency_ladder.py`](../scripts/gpt_oss_concurrency_ladder.py) | Stability / EngineCore repro |

Monitor: [`monitor/gpt_oss.py`](../monitor/gpt_oss.py) · `uptens --tty`

## Documentation map

| Doc | Contents |
|---|---|
| [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md) | **Full scrub results** + what failed |
| [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md) | Phases 0–3, milestones, Phase 2 metal |
| [GPT_OSS_20B_SPEED_2026-12-01.md](GPT_OSS_20B_SPEED_2026-12-01.md) | Evening run + Llama comparison table |
| [GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md](GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md) | Profile A/B (`p150` vs `p150-throughput`) |
| [GPT_OSS_20B_SPEED_tens_2026-11-24.md](GPT_OSS_20B_SPEED_tens_2026-11-24.md) | First GraphRAG / serve baseline |
| [GPT_OSS_CONCURRENCY_STABILIZE_tens_2026-11-27.md](GPT_OSS_CONCURRENCY_STABILIZE_tens_2026-11-27.md) | Concurrency ladder notes |

## Key artifacts (`results/`)

- `gpt_oss_opt_matrix_2026-12-01T2222Z.json` — full scrub summary
- `gpt_oss_tune_*_2026-12-01T2132Z.json` — profile sweep
- `gpt_oss_throughput_*` / `gpt_oss_tune_tp_*` — per-experiment ladders

## Ceilings and next steps

Serve-only scrub plateaued at **~571** honest aggregate (unique prompts). **≥650** needs Phase 2: `models/demos/gpt_oss/` or bundle image updates with Tenstorrent — not more profile permutations alone.