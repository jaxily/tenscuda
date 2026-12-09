# Draft: tt-metal — stock P150x2 mesh expects 4 ETH links, desktop cable has 2

**Update 2026-12-09:** Lab workaround PASS — use `tt_metal_extra/p150_x2_2ch_mesh_graph_descriptor.textproto` (see [DUAL_P150_FABRIC.md](DUAL_P150_FABRIC.md)). Consider upstreaming a 2-link variant or auto-detect.

## Summary

With an inter-P150 fabric link installed, **stock** `p150_x2_mesh_graph_descriptor.textproto` (4 channels) fails:

```
TT_FATAL: Expected 4 eth links from physical chip 0 to physical chip 1
```

Topology discovery (FW **19.15.0**) reports only **2 channels** tray 1 ↔ tray 4.

Smoke: `bash ~/tenscuda/scripts/run_fabric_tp2_smoke.sh`  
Artifact: [results/fabric_tp2_smoke_20261208T1927Z.json](../results/fabric_tp2_smoke_20261208T1927Z.json)  
Topology: [results/dual_p150_topology_20261208.json](../results/dual_p150_topology_20261208.json)

## Environment

- Host: `tens`, Ubuntu 24.04, TT-KMD 2.11.0, tt-smi 6.7.0
- Two p150a Blackhole: PCI `01:00.0`, `04:00.0`
- ETH_LIVE_STATUS: chip0 `0x900000`, chip1 `0x14000000`

## Repro

```bash
export TT_METAL_HOME=~/tt-metal
source ~/tt-metal/python_env/bin/activate
export MESH_DEVICE=P150x2
export TT_METAL_VISIBLE_DEVICES=0,1
export TT_MESH_GRAPH_DESC_PATH=~/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_x2_mesh_graph_descriptor.textproto
export HF_MODEL=unsloth/Llama-3.2-1B-Instruct
cd ~/tt-metal
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32 and not log-probs" -s
```

## Workaround

Use **dual independent** vLLM serves (`TT_METAL_VISIBLE_DEVICES=0` / `1`) — RagMD production layout documented in [RAGMD_MISTRAL_24B.md](RAGMD_MISTRAL_24B.md).

## Ask

- Expected mesh descriptor / ETH port mapping for **2× desktop P150a** with factory link?
- Firmware minimum for fabric between two BH cards on one host?