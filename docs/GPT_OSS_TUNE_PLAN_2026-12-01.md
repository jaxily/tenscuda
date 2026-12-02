# gpt-oss-20b tune plan — 2026-12-01

Goal: raise **honest** serve throughput on 1× P150 without repeating the Llama playbook blindly.  
Measured serve floor/ceiling: [GPT_OSS_20B_SPEED_2026-12-01.md](GPT_OSS_20B_SPEED_2026-12-01.md).

## Phase 0 — baselines (done)

| Profile | c=1 user | c=32 aggregate | Notes |
|---|---:|---:|---|
| `p150-throughput` | **45.6** | **561.9** | [gpt_oss_tune_throughput_std_2026-12-01T2132Z.json](../results/gpt_oss_tune_throughput_std_2026-12-01T2132Z.json) |
| `p150` fused | **96.7** (5× warmup) | **103.2 @ c=4** | [gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json](../results/gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json) |
| `p150` fused cold | ~14 | — | Warmup required; not a card bug |

**Tune lever (no code):** fused profile needs **≥5 warmup requests** before benchmarking c=1. Throughput: keep `max_tokens=128` for aggregate (256 tokens **lowers** c=32 to ~432 — [gpt_oss_tune_throughput_mt256_2026-12-01T2132Z.json](../results/gpt_oss_tune_throughput_mt256_2026-12-01T2132Z.json)).

## Phase 1 — serve / bundle knobs (scrub done 2026-12-01T2222Z)

Full matrix: [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md) · `scripts/gpt_oss_full_optimize.py`

**Best honest aggregate:** `p150-throughput` + vLLM `--max-num-batched-tokens 16384` → **571 @ c=32** (+~1.6% vs stock 565).

Already proven A/B: [GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md](GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md).

| Knob | Fused `p150` | `p150-throughput` |
|---|---|---|
| `max_num_batched_tokens` | 8192 | 32768 |
| `chunked_prefill_decode_steps` | 8 | 0 |
| `GPT_OSS_20B_FUSED_B1` | 1 | 0 |
| `GPT_OSS_20B_TP1_ND_EXPERTS` | balanced | 0 |

**Next experiments (card host):**

1. Custom profile between fused and throughput (e.g. fused B1 on + higher batched tokens) — only if bundle spec is editable or `tt serve … --` passthrough supports it.
2. `max_tokens` sweep (128 vs 512) at fixed c to separate prefill vs decode.
3. `--shared-prompt` ladder for cache-assisted ceiling (document separately from unique-prompt).

Tooling: `scripts/gpt_oss_throughput_ladder.py`, `scripts/gpt_oss_concurrency_ladder.py`.

## Phase 2 — tt-metal / autoport MoE (Llama-analog **kernel** track)

Live 1×P150 path is **`models/autoports/openai_gpt_oss_20b/`** (not QuietBox-only `demos/gpt_oss/fused_decode`).  
Scout + Experiment A: [GPT_OSS_PHASE2_MOE_2026-12-01.md](GPT_OSS_PHASE2_MOE_2026-12-01.md).

| Area | Where | Notes |
|---|---|---|
| Fused batch-1 (TP1) | `autoports/.../fused_b1/` | Needs `FUSED_B1=1` + **`TP1_ND_EXPERTS=balanced`** on 1×1 |
| QuietBox fused decode | `demos/gpt_oss/tt/fused_decode/` | Envelope **1×4 TP=4 only** — not our single card |
| Experts layout | `GPT_OSS_20B_TP1_ND_EXPERTS` | Exp A: balanced on throughput **without** fused → **545** vs **571** (no win) |
| Prefill / geometry | `PREFILL_WIDE_GRID`, `EXPERT_GEOMETRY`, fold SwiGLU | Already on in fast image |
| Prefill grouping | `BATCHED_PREFILL_GROUPS` in demo `ModelArgs` | Length-dependent; not Llama prefill chunk table |

**Work style:** small upstream or bundle PRs + rebench ladder; no tenscuda patch script until we own a repeatable metal change set.  
**Next:** Exp C (geometry baseline A/B) or offline kernel benches (Exp D); Qwen still gated.

## Phase 3 — methodology alignment (optional)

To compare fairly with **Llama 1508/1747**:

- Add lab script to run vendor **GPT-OSS offline / pytest throughput** on P150 (if stable on host), write `results/gpt_oss_metal_b32_*.json`.
- Keep serve ladder as **serving-shaped** metric (OpenAI API, Harmony tokens).

## Targets (serve, unique prompt, max_tokens=128)

| Milestone | Metric | Status |
|---|---|---|
| M1 Reconfirm fused c=1 | ≥90 tok/s/user | **hit** (96.7 w/ warmup 5) |
| M2 Throughput profile c=32 | ≥560 aggregate | **hit** (561.9) |
| M3 Stretch aggregate | ≥650 @ c=32 unique | **open** (serve scrub ceiling ~571; need Phase 2 metal) |
| M4 Stable fused c=4+ | no EngineCore death | **hit** on throughput profile; fused still risky |

## Non-goals

- Applying Llama `Meta-Llama` patches to GPT-OSS.
- Using TensCUDA matrix loop as the 20B speed story.