# TensCUDA performance & learnings log

Hardware: one Tenstorrent Blackhole P150a on PCIe 3.0 x16. **Legacy measurements:** 4-core Intel i7-6700, 8 GB RAM (H110). **Primary host (Nov 2025 upgrade):** Core i7-9700, 32 GB RAM, 1200 W PSU — see [HARDWARE_BASELINE.md](HARDWARE_BASELINE.md) (M4 re-benchmark pending).
Stack: tt-metal v0.82, KMD 2.11.0, pjrt-plugin-tt 1.5.0.dev20260831, torch-xla 2.9.0, torch 2.11.0, transformers 5.17.0.
The prompt is a chat template plus "Explain in two sentences why the sky is blue." Decoding is greedy, 32 new tokens, batch 1.
"Warm" means the runs after the first one in the same process. Each experiment was repeated at least 3x. Raw JSON is in `results/`.

## 1. Getting a working path

| Finding | Detail |
|---|---|
| Route | TT-XLA: `pjrt-plugin-tt` + TT's torch-xla build, in an isolated venv. No system packages changed. |
| Install quirk | The plugin pins torch, torch-xla and tt-lang via direct URLs, so `uv` needs them as explicit requirements. |
| SFPI mismatch | The system SFPI 7.93 rejected the plugin's kernels (`-Werror` on a deprecated macro). Installing SFPI 7.69.0 inside the venv's `pjrt_plugin_tt/tt-metal/runtime/sfpi` fixed it, and the system wasn't touched. |
| Harmless warnings | `Setting power state failed ... Remote I/O error`, unknown motherboard, and an ethernet firmware 1.6.0 note about single-erisc fallback. |

## 2. Correctness bugs found and fixed

| Bug | Symptom | Fix |
|---|---|---|
| Python-wrapping `torch.zeros/empty/tensor/...` | CPU results changed silently (the first SmolLM token went 504 -> 1) because torch's `with torch.device(...)` context keys on the original builtins | Use one `TorchFunctionMode` that rewrites `device="cuda"` kwargs instead |
| `torch.cuda.manual_seed_all` -> `torch.manual_seed` | Infinite recursion, since torch.manual_seed calls cuda.manual_seed_all | Seed the XLA RNG directly |
| Dynamo + `cuda.is_available()==True` | `get_rng_state` IndexError | Stub the CUDA RNG state functions |
| FX codegen + `torch.device` proxy | `NameError: device` in generated code | Restore the real `torch.device` around compiled calls |
| Fused TT softmax | 2.26e-2 rel L2 error even in fp32 (SDPA 2.44e-2) | `exp(x-max) * reciprocal(sum)`: 2.76e-4, SDPA 1.70e-3 |
| Lazy graph never cut in the decode loop | Step time grew linearly (0.39 -> 1.37 s) and 8 compiles took 450 s | `torch_xla.sync()` after each step |

Important: `exp(x-max) / sum` is pattern-matched back into the same inaccurate fused op (2.26e-2).
Multiplying by the reciprocal avoids the match. Plain division, reciprocal, rsqrt, exp and silu are all accurate on their own.

## 3. Op-level parity (TT vs CPU fp32; `scripts/op_parity.py`, HiFi4 + fp32 accumulation)

| Op | fp32 rel L2 | bf16 rel L2 |
|---|---|---|
| matmul 256x384x192 | 1.17e-3 | 1.70e-3 |
| linear 4x256x512 -> 1024 | 1.10e-3 | 1.69e-3 |
| attention scores q@k^T | 1.17e-3 | 1.69e-3 |
| layer_norm 512 | 1.18e-3 | 3.29e-3 |
| rms_norm 512 | 1.48e-3 | 1.91e-3 |
| softmax (fused, before fix) | 2.26e-2 | 2.30e-2 |
| softmax (TensCUDA) | 2.76e-4 | |
| SDPA causal (fused, before fix) | 2.46e-2 | 2.41e-2 |
| SDPA causal (TensCUDA) | 1.70e-3 | |
| silu / exp | 6e-8 / 3e-8 | 1.8e-3 / 2.0e-3 |
| gelu-tanh | 2.0e-4 | 1.7e-3 |
| embedding gather | 1.65e-3 | 0 |
| cumsum | 3.4e-7 | 1.7e-3 |
| argmax | 0 | 0 |
| H2D/D2H roundtrip | bit-exact (fp32, bf16, int32, int64) | |

fp32 matmuls are TF32-class (about 1e-3), not IEEE fp32. Math fidelity does take effect: LoFi raises matmul error to 3.1e-2.

## 4. Token parity

| Model | TT dtype | vs CPU fp32 | vs CPU bf16 | Notes |
|---|---|---|---|---|
| SmolLM2-135M | fp32 | 32/32 | | |
| SmolLM2-135M | bf16, fused softmax | 2/32 | 2/32 | The flip was at a near-tie: fp32 margin 0.12 logit, which is below one bf16 step (0.125) at 29.5 |
| SmolLM2-135M | bf16, TensCUDA softmax | **32/32** | 30/32 | CPU bf16 is the outlier: at token 30 CPU fp32 says " like" (26.76 vs 26.65); CPU bf16 KV-cache decode picks " in" |
| TinyLlama-1.1B | bf16 | **32/32** | **32/32** | Streaming loader |

Per-layer hidden-state check (`scripts/layer_diff.py`, SmolLM2 bf16, fused softmax, at the divergent step):
TT error vs fp32 was 1.0-2.3e-2 per layer, against CPU bf16's own 0.06-3.3e-2, with no single
layer jumping out. In a full (no-cache) forward pass TT already picked the fp32 token. The
flip was rounding plus the fused-softmax error, not a broken op.

## 5. Speed experiments (SmolLM2-135M bf16, 33 tokens, warm decode tok/s, 3 repeats)

| Idea | Warm decode tok/s | First run | Parity | Kept? |
|---|---|---|---|---|
| Stock HF generate (dynamic cache) | not usable: one new compile per token, over 15 min for 32 tokens | | | no |
| Static KV cache + lazy tensors (baseline) | 3.54 / 3.56 / 3.59 | 50 s (5 graphs, 39 s compile) | 32/32 | **yes** |
| Device-resident tokens and positions, no per-token readback (K=1) | 3.60 / 3.56 / 3.51 | 53 s | 32/32 | yes (no gain) |
| K=4 decode steps per graph | 3.94 / 3.96 / 3.93 | 106 s (96 s compile) | **wrong tokens** | no |
| K=8 decode steps per graph | 3.85 / 3.84 / 3.80 | 192 s | **wrong tokens** | no |
| `torch.compile(backend="tt")` | 2.62 / 2.62 / 2.61 | 199 s | **wrong from token 1** | no |
| `torch.compile(backend="openxla")` | 2.62 / 2.60 / 2.61 | 130 s | **wrong** | no |

Learnings:
- **Host-bound (revised; see the measured trace/sync split below).** A py-spy profile of steady decode puts about 94% of the time in Python/torch-xla
  tracing of the HF model (tt_torch's TorchFunctionOverride, TensCUDA's mode, einsum, rotary,
  HF wrappers). Only about 6% is in `torch_xla.sync` (device execute + wait). Reading the token
  back each step isn't the bottleneck, so device residency alone gains nothing.
- Multi-step graphs and dynamo both corrupt HF `StaticCache` in-place updates (the likely
  cause is aliasing or mutation handling across steps). Fixing this, or using a functional
  KV cache, is the precondition for graph replay, the main remaining speed lever.

**Root cause (Nov 2026, `scripts/kv_diagnose.py`):** Multiple decode forwards queued in one lazy
graph before `torch_xla.sync()` (old resident `chunk>1` pattern) produce wrong tokens. The fix is
Neuron-style **one sync per decode forward** (`tenscuda.generate._forward_decode_step`). Resident
decode now syncs inside the chunk loop; chunking only groups host timing, not XLA launches.
Re-benchmark after this change: `python scripts/measure_decode_subset.py` on the P150a (writes
`results/measure_decode_subset_*.json`).

**Measured (`results/kv_diagnose_SmolLM2-135M-Instruct.json`, P150a, 8 new tokens, chunk=4):**

| Path | Parity vs safe | Wall s (incl. compile) |
|---|---|---|
| `static_greedy_generate` | (baseline) | 43.2 |
| Resident, per-step sync | **8/8** | 43.8 |
| Chunked forwards, sync once per launch | **3/8** (wrong from token 3) | 285.3 |

M4 prerequisite (per-step sync + KV correctness) is **verified**. Graph replay must not batch
forwards across sync boundaries.
- Compile cost: the first run compiles 4-5 graphs (prefill, two decode variants, small helpers).
  That takes about 23-39 s, plus the kernel JIT cache in `~/.cache/tt-metal-cache` (about 1.8 GB
  after these runs).

## 6. Loading

| Model | Loader | Load time | Peak RSS after load | Peak RSS end of run |
|---|---|---|---|---|
| SmolLM2-135M | streaming | 0.7 s | 0.70 GiB | 1.10 GiB |
| SmolLM2-135M | `from_pretrained().cuda()` | 0.8 s | 0.70 GiB | 1.09 GiB |
| TinyLlama-1.1B (2.05 GiB bf16) | streaming | 1.0 s | 0.68 GiB | 2.5 GiB |
| TinyLlama-1.1B, CPU fp32 reference | (CPU) | | | 4.16 GiB |

The streaming loader builds the model on `meta`, uploads one safetensors tensor at a time and
rebuilds non-persistent buffers (rotary `inv_freq`) on the CPU. Most of the end-of-run RSS growth
comes from graph compilation (TT-MLIR), not from weights.

## 7. Quantization (bfp8 / bfp4): works with a required fix. Accuracy is verified; memory saving is NOT verified.

**The trap (why it first looked like it worked).** In lazy mode, `torch.ops.tt.weight_dtype_override`
alone is a no-op. tt-mlir only converts weights whose graph argument is marked `parameter`.
The early "quantized" TinyLlama runs (rel err 0.03654 for bf16, bfp8 and bfp4 alike, identical
text) were really bf16.

**The second trap.** torch-xla's in-process graph cache ignores the dtype attribute. When bf16,
bfp8 and bfp4 graphs with the same structure run in one process, they all reuse the first
compiled executable. Every variant below ran in its own process.

Single 2048x2048 linear, 32 tokens, fresh process per variant (`scripts/quant_probe.py`):

| Variant | rel L2 vs CPU fp32 |
|---|---|
| bf16 | 2.88e-3 |
| override bfp8 / bfp4 only | 2.88e-3 / 2.88e-3 (no-op) |
| `parameter` mark only | 2.88e-3 |
| override + `parameter` mark, bfp8 | 7.86e-3 |
| override + `parameter` mark, bfp4 | 1.11e-1 |

TinyLlama-1.1B with all 154 decoder Linear weights converted (`tenscuda.quant.quantize_weights`,
streaming loader). Logits are teacher-forced against CPU fp32 over prompt + 32 tokens
(`scripts/quant_logits.py`); greedy tokens are compared with CPU fp32 (`scripts/load_bench.py`).

| Weights | logits rel L2 | argmax agree (generated) | KL (generated) | greedy tokens vs CPU fp32 | warm decode tok/s (3 runs) | first run |
|---|---|---|---|---|---|---|
| bf16 | 2.32e-2 | 100% | 2.3e-4 | 32/32 | 4.51 / 3.21* / 4.44 | 57 s |
| bfp8 | 2.74e-2 | 100% | 6.5e-4 | **32/32** | 3.90 / 4.03 / 4.02 | 67 s |
| bfp4 | 2.38e-1 | 87.9% | 1.1e-1 | 6/32 (diverges, still fluent) | 4.09 / 4.05 / 4.03 | 63 s |

(*) That run overlapped a model download on the same host.

- bfp8 is close to lossless at this size, and bfp4 is clearly lossy.
- Speed doesn't change, because decoding is host-bound (section 5).
- Host RSS doesn't change either: weights still upload as bf16 (about 0.69 GiB after load in all modes).
- **Device memory saving is unmeasured.** `xm.get_memory_info` returns UNIMPLEMENTED, and the
  conversion is a typecast inside the compiled graph, so the bf16 originals may stay resident.
  Until device DRAM can be measured, don't count on bfp to fit bigger models.

## Host trace vs sync/execute split (SmolLM2-135M, bf16, StaticCache, 32 warm decode steps)

`scripts/trace_cost.py` times each decode step: the Python forward (lazy-tensor tracing to IR) separately
from `torch_xla.sync()` + token readback (graph hash/lookup, transfer, device execution, wait).
Steps 9 to 40 are averaged, with compiled graphs cached.

| Config | Trace ms/step | Sync+exec ms/step | Tokens vs CPU fp32 |
|---|---|---|---|
| default (TensCUDA mode + tt-torch overrides) | 102.8 | 177.6 | match (first 32) |
| tt-torch overrides off | 92.9 | 163.2 | diverge at index 2 |
| all torch-function modes off | 75.3 | 164.7 | diverge at index 2 |

Learnings:
- **This corrects the earlier estimate that ~94% of time is Python tracing.** Direct timing shows tracing
  at about 35 to 37% of a ~280 ms step, with sync/execute at about 60 to 65%. Both need work.
- The torch-function modes cost about 27 ms/step (~10%). This test needs the accuracy-preserving softmax
  override path for parity, so it stays on by default.
- The sync part (about 165 to 178 ms for a 135M model) suggests per-graph launch and transfer overhead
  dominates, not FLOPs. The main targets remain graph replay / trace capture and fewer host-device
  round trips. Native kernel swaps alone will not fix it.
- Raw logs are not committed because they contain machine-specific driver output. The summary is
  `results/trace_cost_SmolLM2-135M.jsonl`.


## Tier 1 model ladder (Nov 21, 2026)

Seven models, one P150a, `scripts/matrix.py` (raw data in `results/matrix/`). All seven are
correct: five match CPU exactly for 32 tokens, and the two Qwen divergences are bf16 near-ties
(see docs/COMPATIBILITY.md).

| model | layers | params | warm tok/s TT | CPU tok/s (dtype) |
|---|---|---|---|---|
| Llama-3.2-1B | 16 | 1.24B | 5.95 | 5.41 (bf16) |
| SmolLM2-1.7B | 24 | 1.71B | 4.59 | 3.70 (bf16) |
| TinyLlama-1.1B | 22 | 1.10B | 4.53 | 6.05 (bf16) |
| Qwen2.5-0.5B | 24 | 0.49B | 4.06 | 6.51 (fp32) |
| SmolLM2-135M | 30 | 0.13B | 3.55 | 15.43 (fp32) |
| Qwen2.5-1.5B | 28 | 1.54B | 3.40 | 2.43 (bf16) |
| SmolLM2-360M | 32 | 0.36B | 3.34 | 7.85 (fp32) |

Learnings:
- **Decode speed tracks layer count, not parameter count.** The 135M model is slower than the
  1.7B one. Per-step time is 9 to 11 ms per decoder layer for all seven models, which fits the host-side
  trace/dispatch cost measured above (about 280 ms/step for 30 layers). On this host, the card
  beats the CPU for Llama-3.2-1B, SmolLM2-1.7B and Qwen2.5-1.5B, but not yet for TinyLlama (CPU
  bf16 is 6.05 tok/s against 4.53) or the sub-0.5B models.
- **Host RAM stays flat at 0.5 to 0.7 GiB anonymous for every model** from 135M to 1.7B. The
  streaming loader keeps host RAM independent of model size. The old "peak RSS at end" figures
  (VmHWM) grew with the model, but that's page cache. RssFile spikes to about the checkpoint size
  during the first readback after the first full forward, then falls back. torch-xla defers
  the actual host-to-device copy until the first execution, so "load 1.0 s" is the time to queue
  the uploads, not to copy them.
- **Teacher-forced parity** (one forward over prompt + the CPU's tokens, then compare argmax at each
  step) separates real bugs from bf16 near-ties. Both Qwen divergences agree teacher-forced
  (32/32 and 31/32, the 31/32 at an exact CPU tie).

## M2 3–4B and first M3 8B (Nov 21, 2026)

Five more `scripts/matrix.py` rows on the same P150a host (`results/matrix/`).

| model | arch | status | warm tok/s TT | first run s | peak anon host RSS | notes |
|---|---|---|---|---|---|---|
| Llama-3.2-3B | llama | works | 3.52 | 108 | 0.56 GiB | 32/32 vs CPU bf16 |
| Qwen2.5-3B | qwen2 | near-tie | 2.63 | 139 | 0.49 GiB | teacher 29/32 |
| Phi-3.5-mini | phi3 | near-tie | 2.67 | 640 | 0.55 GiB | greedy 6/32 at margin 0.25; teacher 31/32; 71 compile graphs |
| Gemma-2-2b-it | gemma2 | works | 2.27 | 792 | 2.20 GiB | loader must set `embed_scale=sqrt(hidden)`; 39 graphs |
| Llama-3.1-8B | llama | works | 3.00 | 198 | **0.52 GiB** | CPU bf16 mmap on 8 GB host; 32/32 greedy + teacher |

Learnings:
- **Llama-3.1-8B on 8 GB host (M3):** TT streaming keeps **0.52 GiB** RssAnon; CPU bf16 reference
  works via mmap (~0.53 GiB anon, ~0.03 tok/s decode). Greedy and teacher-forced **32/32**.
- **Gemma2 loader:** `Gemma2TextScaledWordEmbedding` needs `sqrt(hidden_size)` when rebuilding
  non-persistent buffers; `embed_scale=1.0` made every token wrong (teacher 1/32).
- **Phi / Gemma compile cost:** first runs are 10–13 minutes (many graphs); warm decode is ~2.3–2.7 tok/s.
- **8B warm decode measured at 3.01 tok/s** (32 layers), not a projection.

### M4 compile unlock on Llama-3.1-8B (`tens`, Nov 23)

`scripts/m4_compile_generate_ab.py unsloth/Meta-Llama-3.1-8B-Instruct 32`:

| Path | warm ms/step (decode) | ~tok/s | vs baseline |
|---|---:|---:|---|
| eager (`TENSCUDA_COMPILE=0`) | 205.7 | ~4.9 | — |
| compile unlock (`TENSCUDA_COMPILE=1`) | 90.5 | **~11.0** | **32/32** tokens |

Matrix bench: `scripts/matrix.py MODEL --compile-bench` sets `TENSCUDA_COMPILE=1` for the TT
run. Metal batch-32 on the same card remains **~1079 tok/s** ([TT_METAL_FASTPATH.md](TT_METAL_FASTPATH.md)).

### Bigger-model tok/s coverage (`tens`, Nov 23)

Hypothesis: warm tok/s under compile unlock may not fall monotonically with size (8B compile
~11 tok/s already beats several 2–4B eager rows). New ladder ids live in
`scripts/matrix_models.py` (`MATRIX_BIG`, `COMPILE_SCALE`):

| Suite | Models | Command |
|---|---|---|
| 7B–9B matrix | Qwen2.5-7B, Mistral-7B, Llama-3.1-8B, Gemma-2-9B | `bash scripts/run_tens_matrix_big.sh` |
| Compile scale | 135M → 9B (apples-to-apples `--compile-bench`) | `bash scripts/run_tens_compile_scale.sh` |

`python -m tenscuda bench --list` now includes the same 7B–9B keys. Fill rows into
[COMPATIBILITY.md](COMPATIBILITY.md) after the sweep; 14B+ still waits on M5 bfp.

### vLLM-TT (`tens`, Nov 23)

`~/vllm-tt-plugin` + `docs/install-vllm-tt.sh` in `tt-metal/python_env` (separate from TensCUDA
`.venv`). Offline batch-32 on `tens`: **~886 aggregate output tok/s** (128 new tokens/req;
pytest metal demo **~1079**). Needs `HF_MODEL` + `trace_region_size` 64MiB — see
`docs/TT_METAL_FASTPATH.md` and `results/vllm_offline_b32_tens_2026-11-23.json`.

- **Device memory query: blocked.** Tried and failed: `xm.get_memory_info` (UNIMPLEMENTED),
  `TT_RUNTIME_MEMORY_LOG_LEVEL=program|operation` with `TTMLIR_RUNTIME_LOGGER_LEVEL=DEBUG`
  (no output from the PJRT path), `TT_METAL_MEM_PROFILER=1` (no report), and in-process `ttnn`
  (it shares the plugin's tt-metal, but `ttnn.GetDefaultDevice()` is None and there's no handle
  to the plugin's MeshDevice). `tt::runtime::getMemoryView(Device)` exists in libTTMLIRRuntime
  but isn't reachable from Python or PJRT. A real fix is to implement `PJRT_Device_MemoryStats`
  in pjrt-plugin-tt (upstream). Until then, quantization memory savings stay **unmeasured**.

## 8. Shim maturity (migration logging, Nov 2026)

Inspired by Habana's GPU Migration Toolkit logging and Neuron's API compatibility tables:

| Feature | Env / command |
|---|---|
| Per-API first touch | `TENSCUDA_MIGRATION_LOG=2` |
| Exit summary | `TENSCUDA_MIGRATION_LOG=1` |
| API table | `docs/API_COMPATIBILITY.md` (`python scripts/render_api_compat.py`) |

`torch.cuda.memory_*` tries `xm.get_memory_info` when implemented; otherwise returns `0` and logs
`stub` once. Stream/Event/current_stream are survivability no-ops that call `torch_xla.sync` on
`synchronize()`.

**Functional decode re-bench (Nov 22, 2026, P150a, `measure_decode_subset.py`):**
`results/measure_decode_subset_2026-11-22T043102Z.json` — 1 cold + 3 warm runs, 32 new tokens,
per-step sync (`_forward_decode_step`). Warm tok/s is mean of runs 2–4 (decode-phase only).

| Model | first run s | warm tok/s (runs 2–4) | matrix warm (prior) |
|---|---|---|---|
| SmolLM2-135M | 54.2 | 3.61 | 3.55 |
| TinyLlama-1.1B | 37.3 | 4.61 | 4.53 |
| Llama-3.2-1B | 25.8 | 4.77 | 5.95 |

No parity regression expected: decode path is refactor-only (explicit prefill/decode + same sync
boundaries). Llama-3.2-1B warm is lower than the matrix row — same host variance as other runs;
re-run `scripts/matrix.py` if you need matrix-aligned tok/s columns.

## 9. M4 experiment log

See [M4.md](M4.md). Baseline probe: `scripts/m4_replay_probe.py` (records per-step ms and
cumulative XLA compile count). Avoid `TENSCUDA_RESIDENT_DECODE_IO=1` (recompiles every token).

**Baseline (`results/m4_replay_probe_SmolLM2-135M-Instruct.json`, 32 tokens):** XLA compile count
stays at **4** after the first decode step (no per-token recompile). Steady decode ~**281 ms/step**
(mean steps 2–31) ≈ **3.6 tok/s** — still host/trace bound; M4 must cut trace ms, not add compiles.

**E2 resident decode IO (Nov 22, failed):** `TENSCUDA_RESIDENT_DECODE_IO=1` makes xla compiles climb
3→34 and steps ~21 s — in-place mutation of step tensors defeats graph reuse. Keep fresh
`torch.tensor([[token]])` inputs for now.

**trace_cost (Nov 22, default):** trace **101.6 ms/step**, sync+exec **177.8 ms/step** (steps 9–40).

**E1b cProfile (Nov 22, `m4_trace_profile.py`, 10 warm steps after burn-in):** ~306 ms/step wall;
cumulative Python time dominated by `tt_torch.torch_overrides.__torch_function__` and
`tenscuda._patch._CudaDeviceMode.__torch_function__` (see `results/m4_trace_profile_SmolLM2-135M-Instruct.json`).
Disabling either breaks parity (PERF § trace_cost configs). B3 should target graph capture without
turning overrides off.

**E2 env sweep (Nov 22, `scripts/m4_env_sweep.py`, `results/m4_env_sweep_2026-11-22T084639Z.json`):**
No default change. ``default`` trace 102.8 / sync 177.9 ms (tokens match baseline).
``TENSCUDA_MATH_FIDELITY=hifi2|lofi`` diverge at token 3 (parity fail). ``TENSCUDA_FP32_ACC=0``
and ``TENSCUDA_MIGRATION_LOG=0`` — match tokens, no meaningful ms win.
``TENSCUDA_EXACT_SOFTMAX=0`` — ~13 ms faster sync but wrong tokens (measure-only).

**E3 pad buckets (Nov 22, `m4_pad_bucket.py`, `results/m4_pad_bucket_SmolLM2-135M-Instruct.json`):**
Prompt ~46 tokens + 16 decode. ``pad_to=64`` (``max_cache_len=64``) — first run **45.5 s**, warm **280 ms**, 4 XLA compiles.
``128`` / ``256`` — same compile count, warm ~281 ms; ``256`` first run **56.2 s** (larger StaticCache graph).
Default ``pad_to=64`` unchanged; set ``TENSCUDA_PAD_TO`` only for longer max_new_tokens.

**B3a decode pause modes (Nov 22, opt-in ``TENSCUDA_DECODE_PAUSE_MODES=1``):**
Validated on decode subset (``results/m4_pause_compare_2026-11-22T181456Z.json``, ``m4_pause_parity_gates_2026-11-22.json``):

| Model | Baseline ms/step | Pause ms/step | Δ (faster) | kv | trace_cost tokens |
|---|---|---|---|---|---|
| SmolLM2-135M | 282.1 | 243.2 | 13.8% | 8/8 | 32/32 identical |
| TinyLlama-1.1B | 219.3 | 190.3 | 13.2% | 8/8 | 32/32 identical |
| Llama-3.2-1B | 166.1 | 144.5 | 13.0% | 8/8 | 32/32 identical |

``trace_cost`` split (SmolLM2) barely moves (~102 ms trace); wall ``m4_replay_probe`` drops — pause trims overhead outside the trace/sync buckets cProfile labels (compare ``m4_trace_profile`` **306 → 261 ms/step** wall with pause). **Recommended for benchmarks only** — not default.

**B3b ``XLA_DYNAMO_DISABLE=1`` (Nov 22, measure-only):** trace 102.2 / sync 177.3 ms, tokens match; no default change.

**M4+ stable roadmap (Nov 22):** [COMPILE_AND_SHAPES.md](COMPILE_AND_SHAPES.md), [HARDWARE_BASELINE.md](HARDWARE_BASELINE.md), [TT_UPSTREAM.md](TT_UPSTREAM.md). Optional decode flags: ``TENSCUDA_THIN_DECODE=1``, ``TENSCUDA_LOADER_PREFETCH=1`` (measure before claiming wins).

**Host upgrade (`tens`, Nov 2025 — Nov 22 measured):** Primary SSH host **`tens`**: **Ryzen 7 9700X / ~30 GiB**, Gigabyte B850, IOMMU on, KMD 2.11.0. Legacy **`rock`** (i7-6700 / 8 GiB) tables above stay as historical baseline.

| SmolLM2-135M signal | legacy `rock` | **`tens`** |
|---|---|---|
| `trace_cost` trace / sync ms | ~102 / ~178 | **21.9 / 32.2** (23-Nov) |
| `m4_replay_probe` mean decode ms | ~282 (pause ~243, **14%**) | **53.1** (pause **43.7**, **17.7%**, 23-Nov) |
| Subset warm tok/s (functional decode) | ~3.5 | **~18** |
| Matrix warm tok/s (HF loop) | ~3.55 | **~17.8** (first run **8 s**, compile **9.8 s**) |
| CPU ref tok/s (same host) | ~15 fp32 | **~38 fp32** |

Pause modes still help on **`tens`** (`m4_pause_compare_2026-11-23T070017Z.json`): SmolLM2 **18.9%**, TinyLlama **9.3%**, Llama-3.2-1B **7.4%**. **NVIDIA CUDA reference:** deferred — same matrix prompt/harness on a CUDA box later (`results/nvidia_ref_*.json`).
Speed strategy: [SPEED_RESEARCH.md](SPEED_RESEARCH.md). **Canonical ≥100× CPU write-up: [SPEED.md](SPEED.md).**
Need ≥100× CPU → native stack, not TensCUDA.

### Speed path reconfirm (`tens`, Nov 23 13:09) — Llama-3.1-8B

CPU reference on same host ≈ **3.05 tok/s**. Metal `ttt_compat` performance-batch-32:

| Metric | Value | vs CPU |
|---|---:|---:|
| Aggregate throughput | **1079 tok/s** | **~354×** |
| Per-user | 33.72 tok/s/u | ~11× |
| TTFT | 14.31 ms | — |

PASSED in 33.8 s (JIT cache hot). Artifact: `results/tt_metal_b32_speed_2026-11-23T1309.json`.
Batch-1 metal ~40.5 tok/s/u (~13× CPU). TensCUDA compile matrix ~11–13 tok/s (~4×) — compat only.

**vLLM-TT offline** (`offline_inference_tt`, 256 prompts, max_seqs 32, 128 new tokens, Nov 23 13:12):

| Metric | Value | vs CPU |
|---|---:|---:|
| tqdm output tok/s (final) | **~909** | **~298×** |
| Engine peak generation tok/s | **~927** | **~304×** |

Artifact: `results/vllm_offline_b32_speed_2026-11-23T1312.json`. Metal demo remains the peak aggregate
(~1079 / ~354×). Details: [TT_METAL_FASTPATH.md](TT_METAL_FASTPATH.md).

### E4 native composites + compile default (`tens`, Nov 23)

`scripts/m4_native_compile_ab.py`: `compile` vs `compile` + `TENSCUDA_NATIVE_OPS=sdpa,rms_norm`.

| Model | Parity | compile warm | compile+native warm | Δ |
|---|---|---:|---:|---:|
| SmolLM2-135M | 32/32 | 28.8 ms (~35 tok/s) | 28.7 ms | ~0% |
| Llama-3.1-8B | 32/32 | 90.0 ms (~11 tok/s) | 90.3 ms | ~0% |

**Decision:** `TENSCUDA_COMPILE` **default 1**; E4 stays **opt-in** (no default `TENSCUDA_NATIVE_DEFAULT`).
Artifacts: `results/m4_native_compile_ab_*.json`. See [SPEED.md](SPEED.md).

### Native serve benchmarks (Dec 1, 2026, `tens`)

**Llama-3.1-8B (tt-metal b32, Meta HF id):** factorial patch matrix — stock **1103** → Meta alias **1509** → aggressive **1748** aggregate tok/s. Doc: [LLAMA_P150_CHECK_MATRIX_2026-12-01.md](LLAMA_P150_CHECK_MATRIX_2026-12-01.md), JSON `results/llama_p150_check_matrix_2026-12-01T2153Z.json`, script `run_llama_p150_check_matrix.sh`.

**gpt-oss-20b (vLLM-TT serve):** full profile scrub — best honest unique aggregate **571 @ c=32** (`p150-throughput` + `--max-num-batched-tokens 16384`); **~97 tok/s** single-user fused (`p150` + 5× warmup). Hub: [GPT_OSS.md](GPT_OSS.md), [GPT_OSS_OPT_SCRUB_2026-12-01.md](GPT_OSS_OPT_SCRUB_2026-12-01.md), script `gpt_oss_full_optimize.py`.

Serve ceiling ~571 without `models/demos/gpt_oss/` changes; Llama patches do not apply to gpt-oss.

### Test results index (Nov 23)

Regenerate [TEST_RESULTS.md](TEST_RESULTS.md) after new matrix or native runs:

```bash
python scripts/render_test_results.py
python scripts/export_vllm_offline_json.py /tmp/vllm_offline_b32_speed.log  # after vLLM offline
```

### FAST showcase harness (Nov 23)

`scripts/run_tt_speed_showcase.sh` + `scripts/parse_tt_speed_logs.py` bundle **metal batch-32** +
**vLLM offline** into `results/showcase_*Z.json`. Pitch doc: [SHOWCASE_CUDA.md](SHOWCASE_CUDA.md).

**CUDA → OSS metal (Nov 23):** [CUDA_TO_METAL.md](CUDA_TO_METAL.md). One-card aggregate measure:
`bash scripts/run_fast_aggregate_measure.sh` → showcase + `vllm_*_b32_speed_*.json` + `render_test_results`.
Serve only: `run_tt_serve_fast.sh --bench`; shared hygiene in `scripts/lib/card_hygiene.sh`.
Optional CUDA same-harness: `scripts/nvidia_vllm_bench_ref.sh` → `results/nvidia_ref_*.json`.

**Reconfirm (`tens`, Nov 23 ~13:43 UTC):** metal batch-32 **1078.88 tok/s** (PASSED);
vLLM offline rerun hit `EngineDeadError` — showcase JSON merges prior vLLM artifact
(`results/showcase_2026-11-23T2144Z.json`).

**Optional flags on `tens` (Nov 22):** ``TENSCUDA_THIN_DECODE=1`` — **8/8** kv, **32/32** tokens; ``TENSCUDA_LOADER_PREFETCH=1`` — TinyLlama load **0.66 s → 0.59 s**; full matrix + report in [BENCHMARK_REPORT_tens_2026-11-22.md](BENCHMARK_REPORT_tens_2026-11-22.md).

**Optional flags on legacy rock (Nov 22):** ``TENSCUDA_THIN_DECODE=1`` — parity gate 8/8, 32/32 tokens; ``TENSCUDA_LOADER_PREFETCH=1`` — TinyLlama load **1.46 s → 1.21 s**; matrix ``--pause-benchmark`` on SmolLM2 **14.3%** pause Δ (243.7 ms).
