# Contributions to the Tenstorrent ecosystem

A public record of work from running unmodified PyTorch scripts and production
inference on Tenstorrent Blackhole P150a cards. It is meant to be easy to scan
and to share with Tenstorrent.

Every quantitative claim below is linked to a pull request, a commit, or a
committed result file. Pull requests listed here were **open for review and not
merged** as of 1 December 2026 unless noted otherwise. Please do not treat them
as accepted upstream.

Contributor: [Jake Johnson](https://jaxily.com), [github.com/jaxily](https://github.com/jaxily).

TensCUDA is an unofficial community project and is not affiliated with or
endorsed by Tenstorrent Inc.

## Status

| Work | Where | Status (1 Dec 2026) |
|---|---|---|
| TensCUDA (`.cuda()` adapter, matrix, bench, idle helper) | [jaxily/tenscuda](https://github.com/jaxily/tenscuda) | Public, Apache-2.0; P150 fleet benches on `main` |
| `uptens` (Ubuntu TensCUDA Monitor) | [monitor/](../monitor) and [packaging/](../packaging) | Public on `main` (`uptens` CLI / desktop entry) |
| Terminal monitor (`uptens --tty`) | [`monitor/term.py`](monitor/term.py) | Public on `main` |
| P150 Llama: Meta→Llama, prefill table, DRAM readers (1B–11B) | [tenstorrent/tt-metal#67991](https://github.com/tenstorrent/tt-metal/pull/67991) | **Open** — review requested; not on `tenstorrent/main`. Repro: [MODEL_FLEET_TUNE_PLAN.md](MODEL_FLEET_TUNE_PLAN.md) |
| Mistral Small 3.2 **24B** on 1×P150 (RagMD extract) | [tenstorrent/tt-metal#68846](https://github.com/tenstorrent/tt-metal/pull/68846) | **Open** — [RAGMD_MISTRAL_24B.md](RAGMD_MISTRAL_24B.md) |
| Honor `power_policy` on chardev open | [tenstorrent/tt-kmd#339](https://github.com/tenstorrent/tt-kmd/pull/339) | Open, not merged |
| `tt-smi --sysfs` (no device open, no DMA buffer) | [tenstorrent/tt-smi#294](https://github.com/tenstorrent/tt-smi/pull/294) | Open, not merged |
| `tt-smi --query` / `--format` / `--watch` | [tenstorrent/tt-smi#295](https://github.com/tenstorrent/tt-smi/pull/295) | Open, not merged (depends on #294) |
| `tt-smi --processes` / `--health` / `--topology` | [tenstorrent/tt-smi#296](https://github.com/tenstorrent/tt-smi/pull/296) | Open, not merged (depends on #294) |
| `tt-smi --exporter` (Prometheus, sysfs only) | [tenstorrent/tt-smi#297](https://github.com/tenstorrent/tt-smi/pull/297) | Open, not merged (depends on #294) |
| Opt-in power / clock controls | [compare `main...jaxily:tt-smi:power-controls`](https://github.com/tenstorrent/tt-smi/compare/main...jaxily:tt-smi:power-controls) | On the fork only; pull request not opened; not sent to a live card |
| Idle timeout in the serving stack | — | Proposal drafted for [tt-inference-server](https://github.com/tenstorrent/tt-inference-server); not filed |

## TensCUDA

[TensCUDA](https://github.com/jaxily/tenscuda) is a small Python package that
runs **unmodified PyTorch `.cuda()` scripts** on Blackhole through
[TT-XLA](https://github.com/tenstorrent/tt-xla). It maps PyTorch's CUDA device
API onto the TT-XLA device. It does not translate CUDA kernels. See the
[README](../README.md) and [docs/ARCHITECTURE.md](ARCHITECTURE.md).

### Current compatibility matrix (compile path)

The live matrix in [docs/COMPATIBILITY.md](COMPATIBILITY.md) is generated from
[`results/matrix/`](../results/matrix/) by `scripts/matrix.py`. Setup: one
P150a, batch 1, greedy decode, 32 new tokens, bf16 weights, HiFi4 math with
fp32 accumulation.

As of this writing it covers **15 models from 135M to Gemma-2-9B**. Every row
is `works` or `works (near-tie)` (a near-tie is a first difference at a CPU
top-2 logit margin of ≤ 0.25, treated as a precision effect). Warm decode after
compilation ranges from **3.81 tok/s** (Gemma-2-9B, 32/32 vs CPU) to **20.20
tok/s** (Qwen2.5-0.5B). Selected rows:

| Model | Status | Warm tok/s | Parity vs CPU |
|---|---|---:|---|
| Qwen2.5-0.5B-Instruct | works (near-tie) | 20.20 | teacher-forced 32/32 |
| Llama-3.2-1B-Instruct | works | 19.27 | 32/32 |
| TinyLlama-1.1B-Chat-v1.0 | works | 17.95 | 32/32 |
| Qwen2.5-3B-Instruct | works | 8.29 | 32/32 |
| Llama-3.2-3B-Instruct | works | 8.89 | 32/32 |
| Llama-3.1-8B-Instruct | works | 11.09 | 32/32 (~4× same-host CPU) |
| Gemma-2-9B-it | works | 3.81 | 32/32 |

Grades and stack choice (compat vs native) are in
[docs/MODEL_SCORES.md](MODEL_SCORES.md) and
[`results/model_scores.json`](../results/model_scores.json).

TensCUDA is the Hugging Face `.cuda()` **compatibility onramp**, not the speed
path. On the same card, the **native** stack is much faster:
[docs/SPEED.md](SPEED.md) records **1,079 tok/s** aggregate for Llama-3.1-8B at
batch 32 on tt-metal
([`results/tt_metal_b32_speed_2026-11-23T1309.json`](../results/tt_metal_b32_speed_2026-11-23T1309.json))
and about **909 tok/s** for vLLM-TT offline
([`results/vllm_offline_b32_speed_2026-11-23T1312.json`](../results/vllm_offline_b32_speed_2026-11-23T1312.json)).

### First published ladder (21 November 2026, eager path)

Before the compile-path unlock, [docs/PERF.md](PERF.md#tier-1-model-ladder-nov-21-2026)
published a **tier 1** ladder of **seven models**, all correct, at **3.34–5.95
tok/s**, with host anonymous RSS staying **0.5–0.7 GiB** from 135M to 1.7B
(streaming loader). The same document's **M2** rows added Llama-3.2-3B at
**3.52 tok/s** (32/32) and Qwen2.5-3B at **2.63 tok/s** (near-tie). Those are
the earlier eager-path numbers; the compile-path table above supersedes them
for current speed.

### Community benchmark

`python -m tenscuda bench` is a fixed-harness community benchmark (fixed
prompt, greedy, seed 0, bf16, CPU parity). Results are self-reported.
[docs/LEADERBOARD.md](LEADERBOARD.md) is generated from
[`benchmarks/results/`](../benchmarks/results/). It currently lists two P150a
runs: SmolLM2-135M at 3.55 tok/s and TinyLlama-1.1B at 4.54 tok/s (22 November
2026, firmware 18.10.0.0, KMD 2.11.0).

### Idle auto-stop helper

[tools/idle-autostop](../tools/idle-autostop) can stop an existing OpenAI-compatible
vLLM container after a configurable idle period so the card can drop to its
idle clock, and bring the **same** container back with `tens-llm ensure-up`.
It ships **disabled**. Added in
[347db97](https://github.com/jaxily/tenscuda/commit/347db97651bcbef61e77be804d42e0d1cd93bb2b).

### uptens (Ubuntu desktop monitor)

`uptens` is the TensCUDA card monitor for Ubuntu: a GTK 4 / libadwaita app
that appears in Activities as **TensCUDA Monitor**. It shows stacked,
Resources-style charts for decode speed (tok/s), temperature, power, AI clock
and host memory. Card telemetry (temperature, power, AICLK, card type,
firmware, PCIe link and KMD version) is read from sysfs and hwmon; host RAM
comes from `/proc/meminfo`. Those readings do not use torch. When a TensCUDA
bench or load is running, tok/s and the model name come from an activity log
under `~/.cache/tenscuda/`.

Install from `dist/tenscuda-monitor_0.1.0_all.deb`, or from a checkout with
`scripts/install_monitor_on_host.sh`. See the
[README](../README.md#card-monitor-ubuntu) and
[packaging/README.md](../packaging/README.md).

On `main` the CLI and desktop Exec are still `tenscuda-monitor`
([desktop file](../monitor/tenscuda-monitor.desktop)). The rename to `uptens`
is on the public branch
[`cursor/preserve-client-fixes-2026-11-24`](https://github.com/jaxily/tenscuda/tree/cursor/preserve-client-fixes-2026-11-24)
([8287568](https://github.com/jaxily/tenscuda/commit/8287568c0f311fb8b94c0c05201815a8fc28d9a8)).
That branch also polls MiniMax / tt-model video jobs at `MINIMAX_URL` (default
`http://127.0.0.1:20000`) so the workload chart can show generation progress.

![TensCUDA Monitor (uptens) on a P150a during MiniMax-H3 video generation](images/uptens-desktop.png)

*Live TensCUDA Monitor (`uptens`) on a Blackhole P150a during a MiniMax-H3 video generation (denoising step 6/8, 75 °C, 155 W, AI clock 1,031 MHz, host RAM 5.8/30.5 GiB).*

### Terminal monitor (`uptens --tty`)

A TTY UI that uses the **same sources** as the GTK app and has no GUI
dependencies, intended for SSH. Launch with `uptens --tty` or
`python -m monitor --tty` (also `--term`, `--terminal`, or `-t`). It refreshes
once a second by default (`--interval` or `TENSCUDA_MONITOR_INTERVAL`), draws
framed gauges and sparklines for workload, temperature, power, AI clock and
host RAM, and exits on `q` or Esc.

![uptens --tty on a P150a serving gpt-oss-20b](images/uptens-tty.png)

*Live `uptens --tty` on a Blackhole P150a serving gpt-oss-20b at 13.8 req/min, 68 °C, 95 W, AI clock 1,350 MHz, host RAM 8.2/30.5 GiB.*

A lighter-load capture of the same board (4.0 req/min, 82 W, 68 °C, 1,350 MHz, 8.2/30.5 GiB) is at [`images/uptens-tty-light.png`](images/uptens-tty-light.png).

Added in
[fafef2d](https://github.com/jaxily/tenscuda/commit/fafef2d1176a25e77e322265961316306496847f)
and polished in
[61ea18b](https://github.com/jaxily/tenscuda/commit/61ea18bc84d54b8a4e9db465f0fbbb546e24b4c1).
On **`main`** since the UpTens merge (November–December 2026).

## tt-metal pull request #67991

**[fix(ttt_compat): Meta-Llama→Llama and P150 prefill/DRAM readers (Llama 1B–11B)](https://github.com/tenstorrent/tt-metal/pull/67991)**
(fork branch `jaxily:fix/p150-meta-llama-base-name`, three commits)

Targets `models/ttt_compat` so HF checkpoints named `Meta-Llama-*` share
`Llama-*` device tables on a single Blackhole P150. Without this, common
unsloth Meta-Llama weights skip P150 DRAM-sharded decode readers and fall back
to a 4K prefill chunk. The third commit extends the same paths to Llama-3.2
1B, 3B, and 11B.

Measured batch-32 aggregates and matrices:
[MODEL_FLEET_TUNE_PLAN.md](MODEL_FLEET_TUNE_PLAN.md),
[LLAMA_P150_CHECK_MATRIX_2026-12-01.md](LLAMA_P150_CHECK_MATRIX_2026-12-01.md).
Lab-only until merged into `tenstorrent/tt-metal`; applicators live under
[`scripts/`](../scripts/) (`apply_tt_metal_p150_patches*.py`).

## Driver: tt-kmd pull request #339

**[chardev: honor power_policy on open-path power setting](https://github.com/tenstorrent/tt-kmd/pull/339)**
([`11f1e96`](https://github.com/tenstorrent/tt-kmd/pull/339/commits/11f1e960958de59ee21571dc0d34cf74c761286e))

Firmware bundle **18.10.0.0** rejects the driver's `POWER_SETTING` message and
returns `-EREMOTEIO` / **-121**. Probe and release already skipped power
aggregation when `power_policy=0`, but `admit_chardev_open()` still called
`tenstorrent_update_power_state_locked()` for legacy (non-`O_APPEND`) opens.
That logged `Failed to set initial power state: -121` on every such open.

The patch is a one-line guard so the open path honors `power_policy`, matching
probe/close and the documented use of `power_policy=0` when CMFW is too old
for driver-managed power. It does not change firmware and does not claim idle
clock-down.

On a Blackhole P150a with firmware 18.10.0.0 and an equivalent local patch to
KMD 2.11.0, a legacy-open storm with `power_policy=0` produced **zero** `-121`
warnings (the pull request notes ~207 warnings in ~12 hours before the patch).
The same patch is running on the production card described below.

## tt-smi pull requests #294–#297

All four are credited to Jake Johnson with a [jaxily.com](https://jaxily.com)
link. #295–#297 are based on #294 and will be rebased once it lands. None of
the new commands opens `/dev/tenstorrent/*`.

### [#294 — `--sysfs` lightweight telemetry](https://github.com/tenstorrent/tt-smi/pull/294)

`tt-smi --sysfs` reads ASIC temperature, power, current, voltage, fan, clocks,
heartbeat, thermal trips, firmware versions, PCIe link, open PIDs and power
policy from `/sys/class/tenstorrent`, hwmon and `/proc/driver/tenstorrent`.
No UMD or luwen init, no DMA buffer, no ARC message, no power-state change.
The module is stdlib-only. Hardware-free tests use a fake sysfs tree.

On the production P150a host, `strace` showed zero opens of `/dev/tenstorrent/*`
and zero `0xfa03` ioctls. Readings agreed with `tt-smi -s` to about 0.1 °C.
After switching the 30-second monitor to this path, a six-minute watch logged
**zero** `page allocation failure` messages; a single control `tt-smi -s`
immediately reproduced the order-8 warning.

### [#295 — `--query` / `--format` / `--watch`](https://github.com/tenstorrent/tt-smi/pull/295)

nvidia-smi-style scriptable fields and a repeating sample every N seconds to
CSV or JSON, still sysfs-only. Suitable as a replacement for shell loops
around `tt-smi -s`.

### [#296 — `--processes` / `--health` / `--topology`](https://github.com/tenstorrent/tt-smi/pull/296)

Read-only views: which process (and container) holds each device open, PCIe
current-vs-max and AER / heartbeat health (non-zero exit if unhealthy), and
host-side card topology. Card-to-card Ethernet still needs `tt-smi -ls`, which
opens the device; the output says so. Reset history is omitted because
tt-kmd's per-device `reset_gen` is not exposed in sysfs.

### [#297 — `--exporter`](https://github.com/tenstorrent/tt-smi/pull/297)

A dependency-free Prometheus exporter (`tt-smi --exporter`, default
`127.0.0.1:9844/metrics`). Each scrape uses the #294 snapshot, so it is safe
to poll next to a running workload. Stdlib `http.server` only.

### Power controls (fork branch, not opened)

[jaxily:tt-smi:power-controls](https://github.com/tenstorrent/tt-smi/compare/main...jaxily:tt-smi:power-controls)
adds opt-in `--set-aiclk-max` and `--set-tdp-limit`. Dry-run is the default
(sysfs only, no device open). A live change requires `--allow-power-changes`
and a free card. Firmware 18.10 lacks the host-fmax tag and refuses the
command; TDP limits follow tt-umd and need firmware **19.11** or newer. These
commands have unit tests on a fake device and have **not** been sent to a live
card.

## Root-cause findings

These are the measurements that motivated the sysfs path, also written up in
[tt-smi#294](https://github.com/tenstorrent/tt-smi/pull/294).

- Every UMD `PCIDevice` open eagerly allocates a host DMA buffer of **512 KiB +
  4 KiB** via `TENSTORRENT_IOCTL_ALLOCATE_DMA_BUF` (**ioctl `0xfa03`**).
- tt-kmd services that ioctl with `dma_alloc_coherent(..., GFP_KERNEL)` and no
  `__GFP_NOWARN`. On a long-running host with fragmented memory, the 516 KiB
  request needs an order-8 contiguous block, fails, and logs a full
  `page allocation failure: order:8` stack trace before UMD retries smaller.
  Telemetry still returns, so a 30-second `tt-smi -s` loop looks healthy while
  filling the kernel log.
- That polling loop produced **1,018** such warnings between 29 November and
  the morning of 30 November 2026, all from the monitor, on a P150a running
  firmware 18.10.0.0 and tt-kmd 2.11.0. Switching the monitor to the sysfs
  path took that to **zero** in a six-minute watch; one subsequent UMD
  `tt-smi -s` reproduced the warning immediately.

Suggested follow-ups, not included in the open pull requests:

- **tt-umd:** allocate the PCIe DMA buffer lazily on first DMA use, so
  telemetry-only opens never call `dma_alloc_coherent`.
- **tt-kmd:** pass `__GFP_NOWARN` for large `ALLOCATE_DMA_BUF` requests, since
  UMD already falls back to a smaller size.
- **tt-kmd sysfs / hwmon:** expose GDDR temperatures, the AICLK arbiter /
  clock-limit tags, and the per-device reset counter (`reset_gen`).

## Power findings

- While any process holds the device open in the busy state, a P150 stays at
  the busy AICLK floor of **1,350 MHz** and draws about **83 W**. The card's
  idle clock is **800 MHz**. This is recorded in the
  [tt-kmd#339](https://github.com/tenstorrent/tt-kmd/pull/339) test plan
  (~82–83 W at 1,350 MHz with telemetry unchanged after the warning was
  silenced) and in the
  [power-controls notes](https://github.com/jaxily/tt-smi/blob/power-controls/docs/power-controls.md).
  tt-kmd ORs the power flags of every open file descriptor, so a short-lived
  CLI cannot clock the card down while a server holds it.
- Firmware **18.10** does not publish AICLK arbiter tags **65–68** or **70**,
  so throttle reasons and host-fmax limits are unavailable. TDP limits need
  firmware **19.11** or newer (same gate as tt-umd `set_tdp_limit`).
- An optional idle-timeout in the serving stack (release the device after N
  minutes with no requests, wake on the next request) would let the card
  return to the 800 MHz idle clock. A proposal for
  [tt-inference-server](https://github.com/tenstorrent/tt-inference-server)
  has been drafted and has **not** been filed. The local workaround is
  [tools/idle-autostop](../tools/idle-autostop).

## Production use

A 24/7 GraphRAG medical-evidence pipeline (RagMD) serves **Mistral Small 3.2
24B Instruct** for extract/summary on a P150a (Llama-3.2-3B pre-screen on a
second card when dual-P150 is up). See [RAGMD_MISTRAL_24B.md](RAGMD_MISTRAL_24B.md)
and [tt-metal#68846](https://github.com/tenstorrent/tt-metal/pull/68846).
Earlier production used **gpt-oss-20b** (concurrency **c=2** stable; **c=4**
faulted); gpt-oss throughput notes remain under `docs/GPT_OSS*.md`.

The driver power-policy patch and the sysfs telemetry path were developed next
to this workload. The serving process was not restarted for those tests.

## Hardware

Two Blackhole **P150a** cards (32 GB GDDR6 each); **one is serving now**.
Software on the serving host: firmware bundle **18.10.0.0**, tt-kmd **2.11.0**.
Multi-card / two-P150 tensor parallelism is not implemented in TensCUDA yet
(see the [README](../README.md#honest-limits) roadmap).
