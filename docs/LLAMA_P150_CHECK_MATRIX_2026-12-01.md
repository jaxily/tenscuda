# Llama-8B P150 — all email checks run (`tens`, 2026-12-01)

Isolated re-run of the three email bullets with **git-clean stock** vs layered patches.  
Artifact: [results/llama_p150_check_matrix_2026-12-01T2153Z.json](../results/llama_p150_check_matrix_2026-12-01T2153Z.json)  
Reproduce: `bash scripts/run_llama_p150_check_matrix.sh` (stops gpt-oss serve first).

`HF_MODEL=unsloth/Meta-Llama-3.1-8B-Instruct` · tt-metal pytest batch-32 `performance`.

## Summary table

| Check (email #) | Config | Aggregate tok/s | TTFT ms | max prefill chunk |
|---|---|---:|---:|---:|
| **1 Root cause** (slow path) | stock, default | **1103** | **12.8** | **4096** |
| **2a** Meta→Llama only | `meta`, default | **1509** | 41.8 | 4096 |
| **2b** + P150 prefill row | `meta_prefill`, default | 1505 | 41.8 | **65536** |
| **2c** + DRAM workers 3→2 | `full`, default | 1505 | 41.8 | 65536 |
| **3 Secondary** (no name fix) | stock, aggressive BFP4/LOFI | **1344** | 12.1 | 4096 |
| **3 Secondary** (full patch) | `full`, aggressive | **1748** | 39.5 | 65536 |

## What we proved

1. **Root cause:** Stock path on Meta id sits ~**1103** aggregate with **4K** prefill fallback and fast TTFT — consistent with “wrong base name, P150 specials skipped.”
2. **Patch:** Almost all default gain is **Meta→Llama** (**1103 → ~1509**). P150 **64K** prefill and DRAM workers move chunk/TTFT and tune the last ~1%; default aggregate is already at ceiling after alias.
3. **Aggressive lever:** Same preset **1344 → 1748** with full patch — matches the email’s ~1106→~1346→~1747 story.

## Tooling

- `scripts/apply_tt_metal_p150_patches_selective.py --mode none|meta|meta_prefill|full` (stock via `git checkout`)
- `scripts/run_llama_p150_check_matrix.sh` — six pytest runs, restores `full` at end