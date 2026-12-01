# gpt-oss-20b throughput tune — `tens` 2026-12-01

**Update (evening):** full ladder re-run — [GPT_OSS_20B_SPEED_2026-12-01.md](GPT_OSS_20B_SPEED_2026-12-01.md); next steps — [GPT_OSS_TUNE_PLAN_2026-12-01.md](GPT_OSS_TUNE_PLAN_2026-12-01.md).

Host: **tens** · container `tt-model-gpt-oss-20b-blackhole-fast-p150` · API `:20000`

## Source / stack

| Layer | Location | Version |
|---|---|---|
| Live serve | Docker tt-model fast image | **vLLM 0.26.0.dev4** + TT plugin |
| Host plugin checkout | `~/vllm-tt-plugin` | pulled to latest `main` (includes vLLM 0.33 pin work) |
| Host metal venv vLLM | `~/tt-metal/python_env` | 0.32.0 (not the live gpt-oss path) |
| Upstream reference clone | `~/src/vllm` | shallow clone for reading |

Live serve already uses the aggressive fast profile:

- `max_num_seqs=32`, `max_num_batched_tokens=8192`
- prefix caching + chunked prefill + async scheduling
- TT: `sample_on_device_mode=all`, `trace_region_size≈750MB`, `chunked_prefill_decode_steps=8`
- env: fused B1 / expert geometry / prefill wide grid flags

## Method

New ladder: [`scripts/gpt_oss_throughput_ladder.py`](../scripts/gpt_oss_throughput_ladder.py)

- default **unique prompts** (nonce per request) so prefix-cache does not inflate tok/s
- `--shared-prompt` for cache-hit aggregate behavior

## Results (`max_tokens=128`)

### Unique prompts (honest prefill+decode)

| c | aggregate tok/s | per-user mean | engine |
|---:|---:|---:|---|
| 1 | **~97** | **~97** | OK |
| 2 | ~61 | ~30 | OK |
| 3 | ~63 | ~21 | OK |
| 4 | — | — | **EngineCore dead** (reproduced) |

Artifacts: `results/gpt_oss_throughput_ladder_unique_c123.json`, `results/gpt_oss_throughput_ladder_nocache.json`

### Shared prompt (prefix-cache friendly)

| c | aggregate tok/s | per-user mean | engine |
|---:|---:|---:|---|
| 1 | ~97 | ~97 | OK |
| 8 | ~236 | ~29 | OK |
| 16 | ~235 | ~15 | OK |
| 32 | ~819 | ~26 | OK |

Artifact: `results/gpt_oss_throughput_ladder_cached.json` — treat high-c numbers as **cache-assisted**, not cold multi-prefill peak.

## Profile A/B (same image, 2026-12-01 afternoon)

Switched serve to `--profile p150-throughput`. Diff vs fused `p150`:

| Knob | `p150` (fused) | `p150-throughput` |
|---|---|---|
| `max_num_batched_tokens` | 8192 | **32768** |
| `chunked_prefill_decode_steps` | 8 | **0** |
| `GPT_OSS_20B_FUSED_B1` | 1 | **0** |
| `GPT_OSS_20B_TP1_ND_EXPERTS` | balanced | **0** |

### Unique-prompt results

| c | `p150` agg / user | `p150-throughput` agg / user |
|---:|---|---|
| 1 | **~97 / ~97** | ~46 / ~46 |
| 2 | ~61 / ~30 | ~63 / ~32 |
| 3 | ~63 / ~21 | ~73 / ~24 |
| 4 | **EngineCore dead** | **~110 / ~28** (alive) |
| 8 | — | **~189 / ~24** (alive) |
| 16 | — | **~256 / ~16** (alive) |
| 32 | — | **~560 / ~18** (alive) |

Artifacts: `results/gpt_oss_throughput_p150_throughput_unique*.json`

## Takeaways

1. **Pick by workload:**
   - Max **single-user** decode → `p150` (~97 tok/s).
   - Max **concurrent / aggregate** → **`p150-throughput`** (~560 tok/s unique @ c=32; stable where fused died at c=4).
2. Live serve left on **`p150-throughput`** after this session (`tt serve … --profile p150-throughput`).
3. Host Llama-8B metal/vLLM offline hit **Bus error** after EngineCore crashes; needs `tt-smi` / device reset (`tt device reset` currently blocked — tool missing). Prior measured metal b32 remains ~1079 tok/s.
4. Host `~/vllm-tt-plugin` must stay pinned near **f6fe76b** until metal venv vLLM is upgraded past 0.32 (newer main needs `vllm.v1.core.kv_cache_planning`).

## Reproduce

```bash
ssh tens 'cd ~/tenscuda && python3 scripts/gpt_oss_throughput_ladder.py --levels 1,2,3 --max-tokens 128 --out results/gpt_oss_throughput_ladder_unique_c123.json'
```
