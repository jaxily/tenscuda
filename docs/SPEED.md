# Speed on one P150 — measured (`tens`, Dec 1, 2026)

**Claim (UpTens):** on Blackhole P150, **≥100× CPU** token throughput is real — on the **native**
tt-metal / vLLM-TT path with batching, not on TensCUDA’s TT-XLA matrix loop.

**UpTens** = speed lab + monitor (`uptens`). **TensCUDA** = HF `.cuda()` compat onramp (~4× CPU).
Do not use TensCUDA matrix numbers as the speed story.

**Showcase (one command):** `bash scripts/run_tt_speed_showcase.sh` → `results/showcase_*.json`.
Deck / CUDA narrative: [SHOWCASE_CUDA.md](SHOWCASE_CUDA.md).
Tune log: [THROUGHPUT_TUNE_PLAN_2026-12-01.md](THROUGHPUT_TUNE_PLAN_2026-12-01.md).

**Compat vs speed (all tests in git):** [TEST_RESULTS.md](TEST_RESULTS.md) — regenerate with
`python scripts/render_test_results.py` after new `results/*.json`.

## Headlines (Llama-3.1-8B, same card + host)

CPU reference on `tens` (matrix bf16 mmap greedy): **~3.05 tok/s**.

| Path | Metric | Rate | vs CPU | Artifact |
|---|---|---:|---:|---|
| **tt-metal b32 aggressive + P150 source patches** | aggregate throughput | **1747 tok/s** | **~573×** | [results/tt_metal_mw_aggressive_meta_workers4_2026-12-01T1942Z.json](../results/tt_metal_mw_aggressive_meta_workers4_2026-12-01T1942Z.json) (BFP4/LOFI + Meta→Llama + DRAM×3 + prefill 64K) |
| **tt-metal b32 default + P150 source patches** | aggregate throughput | **1508 tok/s** | **~494×** | [results/tt_metal_mw_default_meta_workers4_2026-12-01T1942Z.json](../results/tt_metal_mw_default_meta_workers4_2026-12-01T1942Z.json) |
| tt-metal b32 aggressive BFP4/LOFI (config only) | aggregate throughput | **1346 tok/s** | **~441×** | [results/tt_metal_b32_aggressive_2026-12-01T1835Z.json](../results/tt_metal_b32_aggressive_2026-12-01T1835Z.json) (top1 **85.4%** vs default **91%**: [acc A/B](../results/tt_metal_token_acc_ab_2026-12-01T1905Z.json)) |
| tt-metal b32 default `performance` (pre-patch) | aggregate throughput | **1106 tok/s** | **~362×** | [results/tt_metal_b32_speed_2026-12-01T1825Z_postupdate.json](../results/tt_metal_b32_speed_2026-12-01T1825Z_postupdate.json) |
| **vLLM-TT offline** (256 prompts, max_seqs 32) | tqdm output / peak gen | **~917 / ~935 tok/s** | **~301× / ~307×** | [results/vllm_offline_b32_speed_2026-12-01T1825.json](../results/vllm_offline_b32_speed_2026-12-01T1825.json) |
| tt-metal batch-1 | tok/s/user | **~40.5** | **~13×** | [TT_METAL_FASTPATH.md](TT_METAL_FASTPATH.md) (Nov 23) |
| TensCUDA compile (`TENSCUDA_COMPILE=1`) | batch-1 warm | **~11–13** | **~4×** | [COMPATIBILITY.md](COMPATIBILITY.md) |

```mermaid
flowchart LR
  CPU["CPU ~3 tok/s"]
  Tens["TensCUDA ~12 tok/s ~4x"]
  Metal1["Metal b1 ~40 ~13x"]
  MetalDef["Metal b32 default patched ~1508"]
  MetalAgg["Metal b32 aggressive patched ~1747"]
  Vllm["vLLM ~917 ~300x"]
  CPU --> Tens
  CPU --> Metal1
  CPU --> MetalDef
  CPU --> MetalAgg
  CPU --> Vllm
```

**Source patches (required for 1508/1747):** `python scripts/apply_tt_metal_p150_patches.py` with `TT_METAL_HOME` set.
Root cause: HF id `Meta-Llama-3.1-8B` missed every `Llama-3.1-8B` P150 path (DRAM readers, prefill chunk table).

**100× CPU** means **aggregate** tokens/s (many concurrent sequences). Single-user batch-1
100× (~300 tok/s) is above metal and RTX 3090-class on one P150 — not the target.

## GPT-OSS-20B (serve path, same P150)

Not comparable to Llama **batch-32 metal** numbers — MoE hybrid model via **tt-model / vLLM-TT** only on this card today.

| Profile | Metric (unique prompts, 128 tok) | Rate | Artifact |
|---|---|---:|---|
| **`p150-throughput`** (+ `max-num-batched-tokens 16384`) | aggregate @ c=32 unique | **~571 tok/s** | [gpt_oss_opt_matrix_2026-12-01T2222Z.json](../results/gpt_oss_opt_matrix_2026-12-01T2222Z.json) |
| same | per-user @ c=1 | **~46 tok/s** | throughput profile |
| **`p150` fused** | per-user @ c=1 | **~97 tok/s** (5× API warmup) | [gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json](../results/gpt_oss_tune_p150_fused_warm5_2026-12-01T2132Z.json) |

**Doc hub:** [GPT_OSS.md](GPT_OSS.md) · Scrub: [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md) · Plan: [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md).

Llama factorial checks (separate model): [LLAMA_P150_CHECK_MATRIX_2026-12-01.md](LLAMA_P150_CHECK_MATRIX_2026-12-01.md).

## What to run for speed

Separate checkout and venv from TensCUDA (see [TT_METAL_FASTPATH.md](TT_METAL_FASTPATH.md)).
**One job on the card.**

### Metal demo (peak aggregate)

```bash
cd ~/tt-metal && source python_env/bin/activate
export TT_METAL_HOME=~/tt-metal PYTHONPATH=$TT_METAL_HOME
export HF_MODEL=unsloth/Meta-Llama-3.1-8B-Instruct

pytest "models/ttt_compat/demo/simple_text_demo.py::test_demo_text[blackhole-1-device_params0-False-performance-batch-32]" -s
# Expect: === Performance metrics === → ~33.7 tok/s/user, ~1079 tok/s throughput
```

### vLLM-TT offline (serving-shaped)

```bash
cd ~/vllm-tt-plugin && source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal PYTHONPATH=$TT_METAL_HOME
export HF_MODEL=unsloth/Meta-Llama-3.1-8B-Instruct MESH_DEVICE=N150

python examples/offline_inference_tt.py --model "$HF_MODEL" \
  --prompts_json examples/prompts.json --num_repeat_prompts 8 \
  --max_seqs_in_batch 32 --greedy_sampling --max_tokens 128 --max_model_len 8192 \
  --additional-config '{"tt": {"trace_region_size": 67108864}}'
```

Serve + `vllm bench serve`:

```bash
bash scripts/run_tt_serve_fast.sh --bench
# or scripts/vllm_bench_llama8b_tens.sh after card hygiene
```

Aggregate measure + JSON: `bash scripts/run_fast_aggregate_measure.sh`.  
Boundary (why not TensCUDA): [CUDA_TO_METAL.md](CUDA_TO_METAL.md).

## Reconfirm session (Dec 1, 2026)

1. Freed card (stopped gpt-oss serve). Updated `tt-metal` → `c476b57637c`, `vllm-tt-plugin` → `557c89f`.
2. Metal batch-32 **PASSED**: average **28.94 ms @ 34.56 tok/s/user (1105.77 tok/s)**.
   Artifact: `results/tt_metal_b32_speed_2026-12-01T1825Z_postupdate.json`.
3. vLLM offline: tqdm **917.47** / peak gen **934.9** tok/s.
   Artifact: `results/vllm_offline_b32_speed_2026-12-01T1825.json`.
4. Trace-size knob sweep (64 vs 128 MiB) was flat. Full write-up:
   [THROUGHPUT_TUNE_PLAN_2026-12-01.md](THROUGHPUT_TUNE_PLAN_2026-12-01.md).
5. Decoder precision sweep (speed + token accuracy): best usable peak remains
   **aggressive_bfp4_lofi ~1345 tok/s @ 85.4% top1**. BFP4 KV hits ~1374 but collapses to
   **62% top1** — not showcaseable. Artifact:
   [results/tt_metal_decoder_sweep_2026-12-01T1907Z.json](../results/tt_metal_decoder_sweep_2026-12-01T1907Z.json).
   Reproduce peak: `bash scripts/run_tt_speed_showcase.sh --aggressive --skip-offline`.

Earlier Nov 23 session (same host, older metal): metal **1079** / vLLM **~909** — see git history.

## Related docs

| Doc | Role |
|---|---|
| [TT_METAL_FASTPATH.md](TT_METAL_FASTPATH.md) | Setup, exact pytest node ids, vLLM install |
| [SPEED_RESEARCH.md](SPEED_RESEARCH.md) | CUDA/ROCm playbook → TT map; strategy |
| [PERF.md](PERF.md) | Running log (includes this session’s tables) |
| [COMPATIBILITY.md](COMPATIBILITY.md) | TensCUDA parity / host RSS (not the speed claim) |
| [HARDWARE_BASELINE.md](HARDWARE_BASELINE.md) | Host `tens` specs |

## TensCUDA “more native” (batch-1 ceiling, Nov 23)

TensCUDA cannot reach metal/vLLM **aggregate** throughput without continuous batching.
On the same card, realistic **batch-1** targets:

| Stack | Llama-8B | SmolLM2-135M | Notes |
|---|---:|---:|---|
| **tt-metal / vLLM** | ~40 / **~900+** aggregate | — | Serving path ([above](#what-to-run-for-speed)) |
| **TensCUDA compile (default)** | **~11 tok/s** | **~35 tok/s** | `TENSCUDA_COMPILE` on by default; `=0` for eager |
| **TensCUDA + E4** (`sdpa,rms_norm`) | ~11 tok/s (no ms win) | ~35 tok/s | **32/32** vs compile-only; keep opt-in |

A/B: `scripts/m4_native_compile_ab.py` on `tens` →
`results/m4_native_compile_ab_*.json`. E4 composites are safe for parity; enable with
`export TENSCUDA_NATIVE_OPS=sdpa,rms_norm` (or `TENSCUDA_NATIVE_DEFAULT=1` after a future
faster plugin). Closing the ~11 → ~40 gap needs upstream device kernels / trace, not more Python.

```bash
# Reproduce E4 vs compile on card
PYTHONPATH=. .venv/bin/python scripts/m4_native_compile_ab.py MODEL 32
```

## Non-goals

- Chasing 100× CPU inside TensCUDA TT-XLA for batch-1.
- Treating matrix warm tok/s (~11–13 on 8B compile) as competitive with CUDA/metal serving.
