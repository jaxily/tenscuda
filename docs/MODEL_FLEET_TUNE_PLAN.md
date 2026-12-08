# Model fleet tune plan — P150 (preview → quality)

Goal: a **ladder of super-tuned models** on one Blackhole P150 for article workflows.

## Measured (batch-32, `ttt_compat`)

| Model | Stock agg / user | Best (full±aggressive) | Gain |
|-------|------------------|------------------------|------|
| **Llama-3.2-1B** | 3697 / 115.5 | **4412 / 137.9** (full+agg) | +19% |
| **Llama-3.2-3B** | 1931 / 60.4 | **2599 / 81.2** (full+agg) | +35% |
| **Llama-3.1-8B** | (prior) | **~1508–1747** agg | done |
| **Llama-3.2-11B** Vision | 1094 / 34.2 | **1723 / 53.9** (full+agg) | **+57%** |

Sources:

- `results/llama_small_p150_matrix_2026-12-01T2314Z.json`
- `results/llama_11b_p150_matrix_2026-12-01T2333Z.json`

Prefill chunk 4K → 64–128K under full patch; DRAM readers 3→2 on fleet gate (1B/3B/8B/11B).

| Tier | Model | Role |
|------|-------|------|
| Preview / outline | **1B** | Ultra-fast draft (~4.4k tok/s) |
| Preview / short | **3B** | Better preview (~2.6k tok/s) |
| Quality article | **8B** | Main write (~1.5–1.7k) |
| Quality + multimodal | **11B** Vision | Tuned text path (~1.7k); vision later |
| Reasoning / heavy | **gpt-oss-20B** | vLLM-TT MoE serve |

## Playbook

1. Baseline `pytest … performance and batch-32`
2. Patch: Meta→Llama alias, **P150 prefill row**, DRAM readers 3→2
3. Optional aggressive BFP4/LOFI decoder
4. Record aggregate + tok/s/user + TTFT

Scripts: `apply_tt_metal_p150_patches_selective.py`, `run_llama_small_p150_matrix.sh`, `run_llama_11b_p150_matrix.sh`, `run_llama_p150_check_matrix.sh`.

## Notes

- **Qwen2.5-7B** asserts 2/4 devices only — not a 1×P150 candidate.
- **gemma-2-9b** already has P150 prefill in tree (fallback if needed).
- **70B** needs multi-P150.

## App wiring (later)

- Preview → 1B / 3B  
- Publish → 8B / 11B  
- Long reasoning → gpt-oss  

## RagMD wiring (implemented)

- **Intake pre-screen:** `unsloth/Llama-3.2-3B-Instruct` on P150 (`~2.6k` agg tok/s tuned) via OpenAI-compatible `/v1/chat/completions`
- **Extract/summary:** Mistral Small **3.2 24B** on `:20000` — [RAGMD_MISTRAL_24B.md](RAGMD_MISTRAL_24B.md) (legacy: `RAGMD_EXTRACT_BACKEND=gpt-oss`)
- **Overnight:** `ragmd/scripts/medical-library/run_prescreen_overnight.sh` + `tenscuda/scripts/serve_llama_32_3b_openai.sh`
- **Docs:** `ragmd/docs/medical-library/model-ladder-prescreen.md`
