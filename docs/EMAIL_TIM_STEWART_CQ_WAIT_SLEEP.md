# Draft email — Tim Stewart / Tenstorrent (host CPU / CQ busy-wait)

**To:** Tim Stewart — confirm address before send (likely `tstewart@tenstorrent.com`).  
**From:** Jake Johnson  
**Subject:** P150 vLLM-TT: host CQ busy-wait pegs CPU ~160% under light load — optional sleep cuts it ~½ (office / Quiet Box heat) with flat tok/s

---

Hi team,

Quick follow-up from the UpTens / tenscuda lab on **host-side heat** while serving on Blackhole **P150** — relevant for Quiet Boxes in offices (Anthony’s note that rooms run hot with boxes in them).

**Symptom:** With vLLM **0.33.0** + **vllm-tt-plugin 0.33.0** (Llama-3.1-8B; same pattern on gpt-oss-20b), the `VLLM::EngineCore` process sits around **~160% CPU** under *light* request load on a Ryzen host with a small cooler — even when the card is doing the real work. True idle (no in-flight requests) is fine (~0%): the engine blocks on its input queue. The burn shows up once decode/CQ waits are active, so a Quiet Box can dump host heat into a small chassis **even at low QPS**.

**Root cause:** In `tt_metal/impl/dispatch/cq_backing.cpp`, `loop_and_wait_with_timeout` polls the completion/fetch queues. When operation timeout is unset (the common path), the untimed branch is a **pure busy-wait** (no yield/sleep). Under light vLLM-TT decode we saw two host threads pegged (~97% + ~88%).

**Fix (default-on, opt-out):** Spin ~128 polls then sleep **50µs** per iteration when `TT_METAL_CQ_WAIT_SLEEP_US` is unset. Set **`0`** for stock yield/busy-wait; set e.g. **`100`** to tune sleep. Optional **`TT_METAL_CQ_WAIT_SPIN`** for the spin budget.

**Measured** — Llama-3.1-8B on one P150, vLLM-TT OpenAI serve, same prompts before/after:

| Metric | Baseline | `TT_METAL_CQ_WAIT_SLEEP_US=50` |
|---|---:|---:|
| Light-load EngineCore CPU | **~157%** | **~74%** (**−53%**) |
| During-bench CPU | ~164% | ~92% |
| Single-stream tok/s mean | ~49.4 | ~49.6 (**≈ flat**, +0.2%) |

**Power / heat (honest ballpark):** We did not run a wall-meter A/B. From the CPU delta (~1.6 → ~0.7 cores of EngineCore under light load, ~**0.8 cores of busy-wait removed**), expect on the order of **~5–15 W less host package draw** while lightly serving — not a card-power win (P150 still ~45–50 W in our sysfs samples). The office-relevant win is **less continuous host spin/heat in a Quiet Box**, especially with a small cooler / Eco-mode CPU, when traffic is light but non-zero. Card TDP and full-throughput decode still dominate total watts; this targets the “always warm host” tax.

**Usage:**
```bash
export TT_METAL_CQ_WAIT_SLEEP_US=50
```

**Upstream PR:** https://github.com/tenstorrent/tt-metal/pull/68168  

We also tried userspace `MONITORX`/`MWAITX` on the hugepage CQ write-pointer (true memory-trigger, no KMD change). On this Ryzen + Blackhole box, PCIe DMA into the CQ hugepage did **not** reliably wake the monitor, so that path fell back to a tight timed wait and did not help.

**IRQ path (lab, in progress on tens):** Blackhole firmware already raises host MSI via `SendPcieMsi` (writes MSI data to the programmed APIC address). We added tt-kmd ioctls `TENSTORRENT_IOCTL_CQ_EVENTFD` + `GET_MSI_MESSAGE`, signal eventfd from the existing MSI IRQ handler, `TT_METAL_CQ_WAIT_MODE=irq` (spin ~20µs then park on eventfd), and dispatch-kernel MSI poke after CQ notify when the host arms `CQ_IRQ_WAIT` in the hugepage. Spike: `scripts/cq_msi_spike.c` (ARC `TT_SMC_MSG_SEND_PCIE_MSI`). Until this is validated on `:18080`, **`TT_METAL_CQ_WAIT_SLEEP_US=50`** remains the production host-only fix.

Happy to share repro commands, result JSONs, or jump on a call.

Best,  
Jake  
https://github.com/jaxily/tenscuda

---

## Numbers note (for us)
- Light-load CPU: **157.2 → 74.1** (−52.9%). During bench: **164.5 → 92.2** (−43.9%).
- tok/s: **49.44 → 49.56** (+0.25%) — well inside the &lt;3% keep threshold.
- Tctl only dropped ~1.5°C in that run (gpt-oss still co-resident on the other card); the CPU% win is the clear signal.
- True idle stays ~0.2–0.4% either way.
- **Power estimate:** ~0.8 cores of spin removed × ~6–15 W/core active spin-ish ⇒ **~5–15 W host** under light load. Not metered. P150 cards unchanged (~48 W + ~42 W sysfs in one sample). Quiet Box office heat: this helps the **host** contribution when serving lightly all day; it will not make a dual-P150 box “cool” under heavy load.

## Attach / link
- https://github.com/tenstorrent/tt-metal/pull/68168
- `results/cpuheat_2026-12-02/cpuheat_baseline.json`
- `results/cpuheat_2026-12-02/cpuheat_patched2.json`
- `results/cpuheat_2026-12-02/cq_wait_sleep.patch` (lab notes; PR is the sleep-only clean version)
