# CQ wait A/B — tens P150 (`:18080`), 2026-12-03

## Functional checks (IRQ path)

| Check | Result |
|---|---|
| Patched `libtt_metal.so` on serve path | OK (`LD_LIBRARY_PATH=build_Release/ttnn:build_Release/lib`) |
| Metal log: `CQ IRQ wait enabled on /dev/tenstorrent/0` | OK (`msi_addr=0xfee00000`, `msi_data=0x0`) |
| Lab MSI spike (`cq_msi_spike.c`) | OK (prior session) |
| vLLM-TT serve reaches `/health` with **`TT_METAL_CQ_WAIT_MODE=irq`** | **FAIL** — hangs >45 min in model warmup (2nd 128-token prefill sweep); no `/health` |
| Same recipe with **`TT_METAL_CQ_WAIT_SLEEP_US=50`** | OK — `/health` in ~2 min, probe completes |

**Likely IRQ gap:** host arms eventfd wait, but completion does not reliably signal the KMD waiter on this box (KMD reports **2.13.1**; lab `cq-eventfd` module may not be active). Until device→MSI→KMD→eventfd is proven, treat IRQ as **init-time broken**, not a CPU win.

## Quantified benefit (sleep50 — production-style fix)

Same probe as `results/cpuheat_2026-12-02/` (idle 5 s, light load 10 s, 8 chat completions, EngineCore `/proc` CPU%).

| Run | CQ mode | Light-load EngineCore CPU | During-bench CPU mean | tok/s mean |
|---|---|---:|---:|---:|
| **Dec 2 baseline** | busy-wait | **157.2%** | 164.5% | **49.44** |
| **Dec 2 sleep50** | `sleep_us=50` | **74.1%** (−53%) | 92.2% (−44%) | **49.56** (+0.25%) |
| **Dec 3 repro sleep50** | `sleep_us=50` (serve on card 0) | **82.9%** (−47% vs Dec 2 baseline) | 101.1% | **32.97** |

Dec 3 tok/s is lower than Dec 2 (different mesh label `N150` vs `P150`, `max_num_seqs=8` serve script vs 16, host cooler ~40 °C Tctl). **CPU reduction story holds**: ~half the light-load host spin vs historical baseline.

### IRQ vs sleep50 (benefit)

**Not measurable end-to-end yet** — IRQ serve does not become healthy. Compared to the proven sleep path:

- **Shippable today:** `TT_METAL_CQ_WAIT_SLEEP_US=50` → ~**50% less** EngineCore CPU under light load, tok/s flat in the controlled Dec 2 run.
- **IRQ lab:** metal + dispatch patches load; **CQ IRQ wait arms**; **no completed bench**. Next: confirm lab KMD loaded, trace MSI after CQ notify, or IRQ falls back to spin (would match baseline CPU, not beat sleep50).

## Artifacts

- `results/cpuheat_2026-12-03/cq_wait_sleep50.json`
- Scripts: `scripts/cq_wait_cpuheat_probe.py`, `scripts/run_cq_irq_matrix.sh`, `scripts/run_cq_irq_bench.sh`
- Tens logs: `/tmp/serve_irq_bench.log` (hang), `/tmp/serve_sleep50.log` (OK)

## Re-run

```bash
# On tens (after card-0 is free):
MODES=sleep50 OUT_DIR=~/results/cpuheat_2026-12-03 bash ~/cq-irq-lab/run_cq_irq_matrix.sh
# IRQ only after KMD + dispatch MSI validated:
MODES=irq ...   # expect 240×5s health wait; abort if no /health by ~30 min
```