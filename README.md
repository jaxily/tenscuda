<p align="center">
  <img src="docs/assets/banner.jpg" alt="UpTens banner" width="100%">
</p>

<h1 align="center">UpTens</h1>

<p align="center"><b>What's up on the card — peak Tenstorrent P150 throughput, then a CUDA onramp that lands.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental-orange.svg">
  <img alt="Hardware: Tenstorrent Blackhole P150" src="https://img.shields.io/badge/hardware-Tenstorrent%20Blackhole%20P150-6f42c1.svg">
</p>

> **Status: EARLY / EXPERIMENTAL.** Measured on one Blackhole P150. Expect rough edges.
> GitHub repo / Python package remain `tenscuda` for now; **UpTens** is the public face.

## Two layers

| Brand | Role | Headline |
|---|---|---|
| **UpTens** | Native speed lab — tt-metal / vLLM-TT, patches, monitor (`uptens`) | **~1747 tok/s** aggregate Llama-8B |
| **TensCUDA** | HF `.cuda()` onramp via TT-XLA (`import tenscuda`) | ~11–13 tok/s — compat, not the speed claim |

## Speed (UpTens) — same P150

Why Tenstorrent beats CPU by **~100×+** on concurrent Llama-8B — **native** stack:

```bash
# On the card host (after TT_METAL_FASTPATH setup)
cd ~/tenscuda && bash scripts/run_tt_speed_showcase.sh --aggressive --apply-patches --skip-offline
```

| Path | Llama-3.1-8B | vs CPU (~3 tok/s) |
|---|---:|---:|
| **tt-metal b32 aggressive + P150 patches** | **~1747 tok/s** | **~573×** |
| **tt-metal b32 default + P150 patches** | **~1508 tok/s** | **~494×** |
| vLLM-TT offline (b32) | ~917 tok/s | ~301× |

Reapply metal fixes: `TT_METAL_HOME=~/tt-metal python scripts/apply_tt_metal_p150_patches.py`.  
**Pitch:** [docs/SHOWCASE_CUDA.md](docs/SHOWCASE_CUDA.md) · **Numbers:** [docs/SPEED.md](docs/SPEED.md) · **Llama tune:** [docs/THROUGHPUT_TUNE_PLAN_2026-12-01.md](docs/THROUGHPUT_TUNE_PLAN_2026-12-01.md) · **gpt-oss-20b:** [docs/GPT_OSS.md](docs/GPT_OSS.md) (scrub: **571 tok/s** unique @ c=32).

Card HUD: `uptens` (GUI) or `uptens --tty`.

## Compat (TensCUDA)

Most AI code assumes CUDA. TensCUDA redirects PyTorch's CUDA device API
(`.cuda()`, `device="cuda"`, `torch.cuda.*`, …) to Tenstorrent via
[TT-XLA](https://github.com/tenstorrent/tt-xla). It does **not** translate CUDA kernels.

Vision / milestones: [docs/VISION.md](docs/VISION.md). Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).  
**Matrix:** [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) · **Parity:** [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) · **Scores:** [docs/MODEL_SCORES.md](docs/MODEL_SCORES.md).  
**Reviewer cheat sheet:** [docs/WHATS_NEW.md](docs/WHATS_NEW.md).
**Upstream contributions:** [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) — open pull requests to tt-kmd and tt-smi, plus production findings.

## Quickstart

```bash
uv venv --python 3.12 .venv
# pjrt-plugin-tt pins torch / torch-xla / tt-lang to direct wheel URLs; uv needs them listed explicitly:
uv pip install --python .venv/bin/python \
  --extra-index-url https://pypi.eng.aws.tenstorrent.com/ --index-strategy unsafe-best-match \
  "torch @ https://download.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl" \
  "torch-xla @ https://pypi.eng.aws.tenstorrent.com/torch-xla/torch_xla-2.9.0%2Bgited8a445-cp312-cp312-linux_x86_64.whl" \
  "tt_lang @ https://pypi.eng.aws.tenstorrent.com/2026-07/tt-lang/tt_lang-1.1.5.dev20260704%2Blight-cp312-cp312-manylinux_2_34_x86_64.whl" \
  pjrt-plugin-tt==1.5.0.dev20260831000501 transformers accelerate pytest
uv pip install --python .venv/bin/python -e .
```

If kernel builds fail with `macro is deprecated provide iptr operands explicitly [-Werror]`,
your system SFPI compiler (`/opt/tenstorrent/sfpi`) is newer than the plugin expects. Put the
matching SFPI (7.69.0 for this plugin) inside the venv instead of changing the system one:

```bash
R=.venv/lib/python3.12/site-packages/pjrt_plugin_tt/tt-metal/runtime
wget https://github.com/tenstorrent/sfpi/releases/download/7.69.0/sfpi_7.69.0_x86_64_debian.txz
tar -xJf sfpi_7.69.0_x86_64_debian.txz -C "$R"     # creates $R/sfpi
```

### Card host (Ubuntu + KMD)

On a bare metal Ubuntu box: install [tt-kmd](https://github.com/tenstorrent/tt-kmd) (we use **2.11.0**),
**disable Secure Boot** if `modprobe tenstorrent` fails with *Key was rejected by service*, then:

```bash
scripts/bootstrap_card_host.sh   # or manual: sudo modprobe tenstorrent
ls -l /dev/tenstorrent/0       # KMD 2.11+: not /dev/tenstorrent0
PYTHONPATH=. .venv/bin/python -c "import tenscuda; print(tenscuda.is_active)"  # True
```

Full host notes: [docs/HARDWARE_BASELINE.md](docs/HARDWARE_BASELINE.md).

Then either add one line to your script:

```python
import tenscuda          # before your own torch code
import torch
model = model.cuda()     # now lands on the Tenstorrent card
```

or leave the script untouched and launch it through TensCUDA:

```bash
python -m tenscuda examples/tinyllama_generate.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

`examples/tinyllama_generate.py` is a plain CUDA-style Hugging Face script with no TensCUDA code in it.

To load models bigger than host RAM, stream weights straight to the card:

```python
from tenscuda.loader import load_causal_lm
model = load_causal_lm("TinyLlama/TinyLlama-1.1B-Chat-v1.0")   # meta skeleton + per-tensor upload
```

## Tested on

| | |
|---|---|
| Card | Tenstorrent Blackhole P150a (one card) |
| Host (current) | **`tens`** — Ubuntu 24.04, **AMD Ryzen 7 9700X**, **~30 GiB RAM**, Gigabyte B850, KMD 2.11.0, Secure Boot off — [HARDWARE_BASELINE.md](docs/HARDWARE_BASELINE.md) |
| Host (legacy) | **`rock`** — i7-6700, 8 GB — historical matrix through Nov 2025 |
| System stack | tt-metal v0.82, KMD 2.11.0, firmware bundle 18.10.0 |
| Python stack | Python 3.12, torch 2.11.0+cpu, torch-xla 2.9.0 (TT build), pjrt-plugin-tt 1.5.0.dev20260831, transformers 5.17.0 |

## Results (measured, one P150a)

Greedy decoding, chat prompt "Explain in two sentences why the sky is blue." (40-46 prompt
tokens), 32 new tokens. "Warm" is after the first run has compiled. Full details are in
[docs/PERF.md](docs/PERF.md).

| Model | dtype | Tokens vs CPU | TT warm decode | TT first run (incl. compile) | CPU (same host) |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | fp32 | 32/32 identical to CPU fp32 | 3.8 tok/s | 99 s | 15 tok/s |
| SmolLM2-135M-Instruct | bf16 | 32/32 identical to CPU fp32 (*) | 3.6 tok/s | 50-67 s | 16.7 tok/s |
| TinyLlama-1.1B-Chat | bf16 | 32/32 identical to CPU fp32 and CPU bf16 | 3.9-4.5 tok/s (about 4.2) | 36-57 s (about 41 s) | 5.5 tok/s bf16, 3.0 tok/s fp32 |

(*) CPU bf16 itself differs from CPU fp32 at token 30 (a logit tie smaller than one bf16 step);
TensCUDA bf16 matches the fp32 reference there.

| Loader | Peak host RSS after load (TinyLlama, 2.05 GiB of weights) |
|---|---|
| `tenscuda.loader.load_causal_lm` (streaming) | 0.68 GiB |

Process peak RSS later reaches about 2.5 GiB, mostly from graph compilation, not weights.

Other checks (all in `tests/`, 18 passing on the P150a):
- Host to device to host transfers are bit-exact for fp32, bf16, int32 and int64.
- fp32 matmul error is about 1.2e-3 relative L2, so it behaves like TF32 on Nvidia GPUs, not true fp32.
- Ops without an XLA lowering run on the CPU. For example, `torch.unique` and `torch.nonzero` run as
  `aten::_unique2` and `aten::nonzero` fallbacks.

**Compatibility matrix (Nov 2026):** 12+ models through **Llama-3.1-8B** (and 7B class) —
[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md). Speed claim (metal/vLLM ≥100× CPU):
[docs/SPEED.md](docs/SPEED.md).

## How it works

```mermaid
flowchart TD
    A["Unmodified PyTorch script<br/>.cuda() / device='cuda' / torch.cuda.*"] --> B["tenscuda patch layer<br/>device mapping, accurate softmax/SDPA,<br/>static-KV-cache greedy decode"]
    B --> C["torch-xla lazy tensors + TT-XLA<br/>PJRT plugin (pjrt-plugin-tt)"]
    C --> D["TT-MLIR compiler -> ttnn / tt-metal kernels"]
    D --> E["Tenstorrent Blackhole P150<br/>(32 GB GDDR6)"]
    L["tenscuda.loader<br/>streaming safetensors (mmap, one tensor at a time)"] -->|"weights straight to device DRAM"| E
    B -. "ops with no XLA lowering" .-> F["CPU fallback (aten)"]
```

## What TensCUDA fixes beyond device mapping

- **Accurate softmax/attention.** On this stack the fused TT softmax has about 2.3e-2 relative
  error, and the error is the same in fp32. TensCUDA emits `exp(x - max) * (1/sum)` and a matching
  SDPA, which cuts the error to 2.8e-4 for softmax and 1.7e-3 for SDPA. Without this fix,
  SmolLM2 diverged from the CPU after 2 tokens; with it, all 32 match. Disable it with
  `TENSCUDA_EXACT_SOFTMAX=0`.
- **Fixed-shape decoding.** Stock HF `generate` grows `input_ids` every step, which forces one
  TT compile per token. On TT, greedy `generate` is routed to a static-KV-cache loop with
  one prefill graph and one reused decode graph.
- **Compile options.** HiFi4 math with fp32 accumulation is the default
  (`TENSCUDA_MATH_FIDELITY`, `TENSCUDA_FP32_ACC`).
- `fp16` is mapped to `bf16` on the device (`TENSCUDA_FP16_TO_BF16=0` to disable).

## Compatibility matrix

Per-model status, parity, speed, compile time and memory are in **[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)**.
The `torch.cuda.*` shim surface (Y / STUB / N) is in **[docs/API_COMPATIBILITY.md](docs/API_COMPATIBILITY.md)**.
Set `TENSCUDA_MIGRATION_LOG=1` for an exit summary of mapped vs stub API touches.
Add a model with one command: `python scripts/matrix.py <hf-model-id>`.

## M4 benchmark environment (decode speed)

Default generate keeps full torch-function modes for parity. For **measured decode speed** on a
P150 (validated on SmolLM2, TinyLlama, Llama-3.2-1B — see [docs/DAY_REPORT_2026-11-22.md](docs/DAY_REPORT_2026-11-22.md)).
On host **`tens`** (Ryzen 9700X), `m4_replay_probe` SmolLM2 is ~**53 ms/step** default, ~**44 ms** with
pause (~**18%** faster); see [BENCHMARK_REPORT_tens_2026-11-22.md](docs/BENCHMARK_REPORT_tens_2026-11-22.md).

```bash
# A/B table (3 models or one model id)
PYTHONPATH=. .venv/bin/python scripts/m4_pause_compare.py

# Single-model probe (writes results/m4_replay_probe_<slug>_pause.json)
TENSCUDA_DECODE_PAUSE_MODES=1 PYTHONPATH=. .venv/bin/python scripts/m4_replay_probe.py \
  HuggingFaceTB/SmolLM2-135M-Instruct 32
```

Optional thin forward (`TENSCUDA_THIN_DECODE=1`) and loader CPU prefetch (`TENSCUDA_LOADER_PREFETCH=1`)
are experimental — run `scripts/m4_pause_parity_gate.py` after changes. Shape buckets and JIT cache:
[docs/COMPILE_AND_SHAPES.md](docs/COMPILE_AND_SHAPES.md). Host records: [docs/HARDWARE_BASELINE.md](docs/HARDWARE_BASELINE.md).

Matrix rows can record pause delta: `python scripts/matrix.py MODEL --pause-benchmark`.
Decode uses **compile unlock by default**; use `TENSCUDA_COMPILE=0` or `matrix.py --eager-bench` for the slow path.
Optional E4: `TENSCUDA_NATIVE_OPS=sdpa,rms_norm` (see [docs/SPEED.md](docs/SPEED.md)).

## Card monitor (Ubuntu)

A GNOME System Monitor–style live view of the Tenstorrent card (temperature, power, AI clock,
host memory) plus the current TensCUDA workload when a bench/load is running.

![TensCUDA Monitor (uptens) on a P150a during MiniMax-H3 video generation](docs/images/uptens-desktop.png)

*Live TensCUDA Monitor (`uptens`) on a Blackhole P150a during a MiniMax-H3 video generation (denoising step 6/8, 75 °C, 155 W, AI clock 1,031 MHz, host RAM 5.8/30.5 GiB).*

A terminal UI (`uptens --tty`) uses the same sources, has no GUI dependencies, and is meant
for SSH. On `main` the desktop command is still `tenscuda-monitor`; the `uptens` CLI and
`--tty` mode are on
[`cursor/preserve-client-fixes-2026-11-24`](https://github.com/jaxily/tenscuda/tree/cursor/preserve-client-fixes-2026-11-24).

![uptens --tty on a P150a serving gpt-oss-20b](docs/images/uptens-tty.png)

*Live `uptens --tty` on a Blackhole P150a serving gpt-oss-20b at 13.8 req/min, 68 °C, 95 W, AI clock 1,350 MHz, host RAM 8.2/30.5 GiB.*

**Install from the `.deb`** (Ubuntu 24.04):

```bash
sudo apt install ./dist/tenscuda-monitor_0.1.0_all.deb
# rebuild: bash scripts/build_monitor_deb.sh
```

Or from a git checkout without the package:

```bash
sudo apt install python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1
bash scripts/install_monitor_on_host.sh
```

Then open **UpTens Monitor** from Activities, or run `uptens`.
Terminal (no GUI): `uptens --tty` or `python -m monitor --tty`.
See [packaging/README.md](packaging/README.md).

## Idle auto-stop for a local vLLM container

An optional helper in [tools/idle-autostop](tools/idle-autostop) can stop an existing vLLM Docker
container after a configurable idle period so the card can drop to its idle clock, then bring the
same container back with `tens-llm ensure-up`. Disabled by default. See that README for safety
gates, systemd install, and rollback.

## gpt-oss Docker CQ-wait sleep (tens)

The stock `gpt-oss-20b` image ships its own `libtt_metal.so` (Ubuntu 22.04, glibc 2.35). A host-built patched lib will not load in that image (`GLIBC_2.38` / `GLIBCXX_3.4.32`). Build the patch with gcc-12 inside the image instead:

```bash
# image-rev worktree + patch, then:
bash scripts/build_gpt_oss_lib_in_image_glibc.sh   # new tag …-dp-cqsleep, does not swap live
```

Swap and roll back (card 1, :20000):

```bash
bash scripts/gpt_oss_patched_run.sh    # stops stock, starts …-nopc-cqsleep
bash scripts/gpt_oss_restore_stock.sh  # removes the test container, starts stock again
```

c=2 bench on 3 Dec 2026 (10 × 512 tokens): EngineCore CPU 296.9% → 209.9%, tok/s 64.49 → 64.43 (flat), k10temp about 4°C cooler. Details in [results/gpt-oss-cqsleep-2026-12-03/SUMMARY.md](results/gpt-oss-cqsleep-2026-12-03/SUMMARY.md). Do not use `TT_METAL_CQ_WAIT_MODE=irq`.

## Benchmark your card

A speedtest-style standard benchmark: fixed prompt, 32 new tokens, greedy decoding, seed 0,
bf16 weights, 1 cold + 3 warm runs, plus a CPU parity check.

```bash
python -m tenscuda bench                       # SmolLM2-135M (default)
python -m tenscuda bench --model tinyllama --quick
python -m tenscuda bench --list                # standard models
```

It prints a summary card with warm tok/s, first-run and compile time, first-token latency,
CPU parity (pass, near-tie or fail), peak host RAM, card temperature and power, and the detected
config (card, firmware, KMD, pjrt-plugin-tt, torch, CPU, RAM, OS, TensCUDA commit).

**Nothing is uploaded.** The result JSON (schema `tenscuda-bench/1`) has hostnames, usernames,
paths and IP addresses removed. It's printed in full, then written only after you confirm (or pass
`--yes`). To share it, paste it into a [Benchmark result](https://github.com/jaxily/tenscuda/issues/new?template=benchmark-result.yml)
issue, or open a PR adding it to `benchmarks/results/`. The [leaderboard](docs/LEADERBOARD.md) is
generated from those files by `python scripts/build_leaderboard.py`.

## Honest limits

- **Need GPU-class / ≥100× CPU throughput?** Use native tt-metal / vLLM-TT
  ([docs/SPEED.md](docs/SPEED.md)) — not the TensCUDA matrix loop (~4× CPU on 8B).
- **Slower than the CPU on tiny models (TensCUDA path).** Decoding is host-bound: torch-xla re-traces the
  Python model every token (about 0.25 s per step on a 2015-era 4-core CPU), while the card
  itself is busy for only about 6% of the step. Small models are therefore slower than running
  them on the CPU. Llama-3.1-8B still decodes at about **3.0 tok/s** warm on this host (see matrix).
- **Quantization is experimental.** `tenscuda.quant.quantize_weights(model, "bfp_bf8")` uses
  TT-XLA's weight-dtype pass. On TinyLlama, bfp8 keeps 32/32 token parity and bfp4 is clearly
  lossy (87.9% argmax agreement). Device-memory savings are **not** verified, and speed doesn't
  change. Switching dtypes inside one process reuses stale cached graphs. See docs/PERF.md section 7.
- **Single card only.** Multi-card / two-P150 tensor parallelism isn't implemented.
- **No CUDA extensions.** flash-attn, bitsandbytes, xformers, custom CUDA kernels, Triton
  kernels and most ComfyUI custom nodes are unsupported.
- `torch.compile(backend="tt")` and multi-step fused decode graphs currently produce **wrong
  tokens** with HF's StaticCache, so they are off by default. See docs/PERF.md.
- Batch size 1, greedy decoding only on the fast path. Sampling and beam search fall back to
  stock HF `generate`, which recompiles every token.
- `torch.cuda` memory statistics are stubs that return 0.

## Tests

```bash
python -m pytest -q tests/       # needs a Tenstorrent card; skips otherwise
python scripts/op_parity.py      # per-op error table -> results/op_parity.json
```

## Roadmap

1. Graph replay for decode (no per-token Python re-trace), the main speed lever — [docs/M4.md](docs/M4.md).
2. Token parity on 8B+ without a host CPU reference; verified bfp8/bfp4 **device** memory savings.
3. Native-kernel swaps (matmul, SDPA, RMSNorm, rotary) where TT-XLA is slow.
4. Sampling (top-k/top-p) on the fast path.
5. Two-card (2x P150) model splitting.
6. Encoder (BERT-style) and vision model coverage.

## Contributing

Compatibility reports, bug reports and PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
"Model compatibility report" issue template. Every number in this repo has to come from a committed measurement.
A record of upstream work on tt-kmd and tt-smi is in [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

---

UpTens / TensCUDA is an unofficial community project and is not affiliated with or endorsed by Tenstorrent Inc.
