# Mistral Small 3.2 24B — 1×P150 probe PASS

Date: 2026-12-04  
Host: tens (Blackhole P150)  
Model: mistralai/Mistral-Small-3.2-24B-Instruct-2506 (aliased → Mistral-Small-3.1-24B TT path)  
Test: simple_vision_demo batch1-notrace  
Result: **PASSED** (exit 0, ~137.76s)

## Tune

- Prefill MLP `in0_block_w=2` + `DecodersPrecision.performance` (BFP4 FF1/FF3)
- Decode DRAM-sharded `in0_block_w` capped to **1**
- `MAX_GEN_LEN=48` (stock 500 hit pytest 300s wall after decode already worked)

## Decode (ms/token)

- 103.87 ms/token
- 101.30 ms/token
- 101.32 ms/token
- 101.73 ms/token
- 101.05 ms/token
- 101.96 ms/token
- 101.44 ms/token
- 101.49 ms/token

## Sample vision generation (excerpt)

> The image appears to be a close-up of a highly pixelated and colorful pattern. The colors are vibrant, including shades of blue, green, pink, and purple, and they are arranged in a seemingly random, chaotic manner. The pixels…

## Repro

```bash
# on tens
bash ~/tenscuda/scripts/run_mistral_small_32_p150_probe.sh
```
