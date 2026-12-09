# Dual Blackhole P150: fabric link, TP2, and RagMD layout

## Two modes (do not confuse)

| Mode | Cable | What you get |
|------|--------|----------------|
| **Dual independent serve** | Not required | Two vLLM/tt processes: `TT_METAL_VISIBLE_DEVICES=0` vs `1`. **RagMD today.** |
| **Fabric TP2** | **Required** | One model across both chips: `MESH_DEVICE=P150x2`, `TT_MESH_GRAPH_DESC_PATH=…/p150_x2_mesh_graph_descriptor.textproto`. |

The inter-P150 fabric link is **necessary but not sufficient** for TP2 — software mesh + idle both cards + a TP-aware workload (tt-metal `ttt_compat` demo or vLLM-TT TP profile).

## Topology snapshot (`tens`, 2026-12-08)

Artifact: [results/dual_p150_topology_20261208.json](../results/dual_p150_topology_20261208.json)

- **Chip 0** — PCIe `0000:01:00.0`, p150a  
- **Chip 1** — PCIe `0000:04:00.0`, p150a  
- **Driver:** TT-KMD 2.11.0 · **tt-smi** 6.7.0  
- **ETH_LIVE_STATUS** differs per chip (`0x900000` vs `0x14000000`) — consistent with linked Ethernet fabric telemetry.

Verify anytime (idle host):

```bash
export PATH="$HOME/.local/bin:$PATH"
tt-smi -ls
tt-smi -s | python3 -m json.tool | less
```

Upstream `tt-smi --topology` ([#296](https://github.com/tenstorrent/tt-smi/pull/296)) is not merged; use `-ls` + ETH telem until then.

## RagMD production layout (Dec 2025)

Not the old “3B filter + gpt-oss :20000” sketch — live factory on `tens`:

| Lane | Model | Card | Port | Served id |
|------|--------|------|------|-----------|
| Extract | Mistral Small 3.2 24B | 0 | **20002** | `mistral-small-3.2-24b` |
| Verify | Llama 3.1 8B | 1 | **20003** | `llama-3.1-8b-verify` |

GraphRAG defaults: `ragmd_graphrag/config.py` → `http://127.0.0.1:20002/v1`, model `mistral-small-3.2-24b`.

Launch: [`scripts/serve_ragmd_mistral_24b_vllm.sh`](../scripts/serve_ragmd_mistral_24b_vllm.sh) (mirror of `~/ragmd/scripts/serve_mistral_prescreen.sh`).

## Fabric TP2 validation

### Full matrix (1B–11B × pcie + fabric)

```bash
cd ~/tenscuda
SKIP_FABRIC_TP2=0 bash scripts/run_llama_dual_p150_config_matrix.sh
```

**Stops** docker gpt-oss and needs both cards free ~1–2 h.

### Smoke (1B fabric only)

```bash
cd ~/tenscuda
bash scripts/run_fabric_tp2_smoke.sh
```

Default: briefly stops vLLM on `:20002` / `:20003`, runs one `P150x2` pytest, restarts RagMD serves. Result JSON: `results/fabric_tp2_smoke_*.json`.

Historical: [llama_dual_p150_config_matrix_2026-12-02T2024Z.json](../results/llama_dual_p150_config_matrix_2026-12-02T2024Z.json) — all `fabric_tp2` legs failed.

**2026-12-08** stock `p150_x2_mesh_graph_descriptor.textproto` (4 channels) **failed** — host only has **2 ETH channels** between cards.

**2026-12-09 PASS** with lab descriptor [`tt_metal_extra/p150_x2_2ch_mesh_graph_descriptor.textproto`](../tt_metal_extra/p150_x2_2ch_mesh_graph_descriptor.textproto):

- Llama-3.2-1B batch-32: **~5737 tok/s aggregate** — [fabric_tp2_1b_PASS_20261209T0130Z.json](../results/fabric_tp2_1b_PASS_20261209T0130Z.json)

```bash
export MESH_DEVICE=P150x2 TT_METAL_VISIBLE_DEVICES=0,1
export TT_MESH_GRAPH_DESC_PATH=~/tenscuda/tt_metal_extra/p150_x2_2ch_mesh_graph_descriptor.textproto
```

Use `bash scripts/run_fabric_tp2_smoke.sh` (defaults to 2ch descriptor on `tens`).

RagMD / vLLM Mistral 24B remain **single-card** until a TP2 serve profile is tuned; combining cards is proven on tt-metal demos first.

## Roadmap decision

| If fabric smoke… | Action |
|------------------|--------|
| **Passes** (`pytest_rc: 0`) | Optional: TP2 benches for 8B/11B; **not** required for Mistral 24B (fits 1×P150). Consider tt-metal issue only if regressions. |
| **Fails** | Attach smoke log + `dual_p150_topology_*.json` to Tenstorrent (fabric descriptor / tt-metal revision). **Keep** dual independent RagMD as primary. |
| **Independent only** | No cable work needed; use two ports (20002 + 20003) — current best practice. |

**Not on 2×P150:** Llama-70B (needs TP=4 QuietBox/LoudBox). See [EMAIL_FLEET_AND_70B_HARDWARE.txt](EMAIL_FLEET_AND_70B_HARDWARE.txt).

TensCUDA `import tenscuda` compat path remains **single-card** ([README](../README.md)); fabric is native tt-metal / vLLM-TT only.