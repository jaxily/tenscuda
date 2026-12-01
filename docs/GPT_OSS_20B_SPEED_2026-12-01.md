# gpt-oss-20b speed — `tens` 2026-12-01 (evening)

Host: **tens** · 1× Blackhole **P150** · bundle `jashansinghTT/gpt-oss-20b-blackhole-fast`  
Stack: **vLLM 0.26.0.dev4** + tt-model fast image · OpenAI API `:20000`

Method: [`scripts/gpt_oss_throughput_ladder.py`](../scripts/gpt_oss_throughput_ladder.py) — **unique prompts** per request (`max_tokens=128`), no prefix-cache inflation.

Prior context: [GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md](GPT_OSS_THROUGHPUT_TUNE_tens_2026-12-01.md), [GPT_OSS_20B_SPEED_tens_2026-11-24.md](GPT_OSS_20B_SPEED_tens_2026-11-24.md).

## Headlines

| Profile | Best use | Peak in this run | Artifact |
|---|---|---:|---|
| **`p150-throughput`** | Multi-user / aggregate | **562 tok/s @ c=32**, **46 tok/s/user @ c=1** | [results/gpt_oss_tune_throughput_std_2026-12-01T2132Z.json](../results/gpt_oss_tune_throughput_std_2026-12-01T2132Z.json) |
| **`p150` (fused)** | Single-user decode | **97 tok/s @ c=1** (after **5× warmup**), **103 agg @ c=4** | [results/gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json](../results/gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json) |

Early fused run without warmup: **~14 tok/s @ c=1** — not a regression; engine needs several decode cycles before fused path is hot ([gpt_oss_throughput_20b_p150_fused_2026-12-01T2125Z.json](../results/gpt_oss_throughput_20b_p150_fused_2026-12-01T2125Z.json)).

Automated sweep: `bash scripts/gpt_oss_profile_sweep.sh` on **tens**.

## `p150-throughput` ladder

| c | Aggregate tok/s | Per-user mean |
|---:|---:|---:|
| 1 | 45.6 | 45.6 |
| 2 | 63.0 | 31.5 |
| 4 | 107.4 | 26.9 |
| 8 | 185.3 | 23.2 |
| 16 | 261.1 | 16.3 |
| **32** | **560.1** | 17.5 |

Engine **alive** through c=32 (fused `p150` profile previously died at c=4 in older sessions).

## Reproduce

```bash
ssh tens 'export PATH="$HOME/.local/bin:$PATH"
tt serve jashansinghTT/gpt-oss-20b-blackhole-fast --profile p150-throughput --device p150
cd ~/tenscuda && python3 scripts/gpt_oss_throughput_ladder.py \
  --levels 1,2,4,8,16,32 --max-tokens 128 \
  --out results/gpt_oss_throughput_20b_2026-12-01T2115Z.json'
```

**Full scrub (2026-12-01T2222Z):** [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md) — best unique aggregate **571** via `tt serve … -- --max-num-batched-tokens 16384`.

Live serve left on stock **`p150-throughput`** (re-run recommend command in scrub doc for +1.6% aggregate).

## Can we tune 20B like Llama-8B?

**Same lab discipline, different stack.** Llama’s big win was **tt-metal `ttt_compat`** (batch-32 pytest aggregate + `model_config` decoder JSON + P150 source patches). GPT-OSS-20B on your card today is almost entirely **vLLM-TT serve** — not the same code path.

| Llama-8B lever | Applies to gpt-oss-20b? |
|---|---|
| `Meta-Llama` → `Llama` / prefill table / DRAM readers (`apply_tt_metal_p150_patches.py`) | **No** — different model; `gpt-oss-20b` id is explicit in GPT-OSS `ModelArgs`. |
| Aggressive `decoder_config_file` (BFP4/LOFI on `ttt_compat`) | **Not today** — GPT-OSS `ModelArgs` **ignores** the `optimizations` argument ([`models/demos/gpt_oss/tt/model_config.py`](https://github.com/tenstorrent/tt-metal/tree/main/models/demos/gpt_oss)). |
| Serve profile / vLLM batching (`max_num_seqs`, chunked prefill, trace region) | **Yes — primary knob** (`p150` vs `p150-throughput`; env like `GPT_OSS_20B_FUSED_B1`, `GPT_OSS_20B_TP1_ND_EXPERTS`). Already ~2× aggregate vs fused at high c. |
| tt-metal **source** (fused decode, expert geometry, MoE kernels) | **Yes — Phase 2** — work lives under `models/demos/gpt_oss/` (+ bundle image), not `ttt_compat`. Upstream / bundle PRs, not the Llama patch script. |
| Comparable **b32 aggregate pytest** headline | **Not wired yet** in the lab — need a GPT-OSS blackhole demo/bench job (or vendor offline bench) for apples-to-apples with 1508/1747. |

**Practical parallel to the 8B plan:**

1. **Phase 0 — honest baselines** (this doc): ladder JSON on both profiles after **card hygiene** (reboot if `tt model stop` warns on hugepages).
2. **Phase 1 — profile / vLLM knobs** (mostly done Dec 1): extend with custom bundle overrides (`tt serve … -- --max-num-batched-tokens …`) only where bundle allows; document in `results/gpt_oss_*.json`.
3. **Phase 2 — metal source** (if chasing >560 aggregate or >97 single-user): MoE fused path, expert ND layout, prefill grouping — coordinate with Josh / tt-model bundle owners; lab mirror in `TT_METAL_HOME` + container rebuild.
4. **Phase 3 — don’t mix cards**: stop gpt-oss serve before Llama metal benches (shared P150).

Roadmap file (next steps only): [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md).