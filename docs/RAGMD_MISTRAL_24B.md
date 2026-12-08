# RagMD extract: Mistral Small 3.2 24B on P150

Production **GraphRAG extract/summary** on the medical library stack uses **Mistral Small 3.2 24B Instruct** (~24B dense), not gpt-oss-20b.

| Role | Model | Card | Port (typical) |
|------|--------|------|----------------|
| Intake pre-screen | `unsloth/Llama-3.2-3B-Instruct` | P150 #0 | `:20001` |
| Extract / summary | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | P150 #1 | `:20000` |

Naming: **3.2** is the Mistral Small generation; **24B** is the parameter count.

## tt-metal bring-up

Dense 24B on **one** Blackhole P150 needs the `ttt_compat` patches (or [tt-metal#68846](https://github.com/tenstorrent/tt-metal/pull/68846) when merged):

```bash
bash ~/tenscuda/scripts/apply_mistral_p150_tt_metal.sh
```

Validated demo: [results/mistral_small_32_p150_PASS_2026-12-04.md](../results/mistral_small_32_p150_PASS_2026-12-04.md) (~101 ms/token decode batch-1).

## RagMD env

```bash
export EXTRACT_BASE_URL="http://127.0.0.1:20000/v1"
export EXTRACT_MODEL="mistralai/Mistral-Small-3.2-24B-Instruct-2506"
export SUMMARY_BASE_URL="$EXTRACT_BASE_URL"
export SUMMARY_MODEL="$EXTRACT_MODEL"
```

Pre-screen (optional): `RAGMD_LLM_PRESCREEN=1`, `PRESCREEN_BASE_URL=http://127.0.0.1:20001/v1`.

## Dual-card bring-up

```bash
bash ~/tenscuda/scripts/serve_ragmd_dual_p150.sh
```

Defaults to Mistral extract on device 1; legacy gpt-oss:

```bash
RAGMD_EXTRACT_BACKEND=gpt-oss bash ~/tenscuda/scripts/serve_ragmd_dual_p150.sh
```

## Serve command (fill in)

OpenAI-compatible serving is not checked into this repo. On the card host, set once:

```bash
export RAGMD_MISTRAL_SERVE_CMD='…'
bash ~/tenscuda/scripts/serve_ragmd_mistral_24b.sh
```

Paste the working command into this doc or a one-line file under `ragmd/` so the fleet matches production.

## Ops

- **`uptens`** prescreen probe targets the 3B lane; extract health is `:20000/v1/models` (same pattern as gpt-oss).
- Tune **GraphRAG concurrency** for stability on 24B (measure; do not assume gpt-oss c=2 limits).
- Community lab: [jaxily/tenscuda](https://github.com/jaxily/tenscuda) · upstream PR [#68846](https://github.com/tenstorrent/tt-metal/pull/68846).