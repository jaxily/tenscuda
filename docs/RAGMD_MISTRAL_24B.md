# RagMD extract: Mistral Small 3.2 24B on P150

Production **GraphRAG extract/summary** on the medical library stack uses **Mistral Small 3.2 24B Instruct** (~24B dense), not gpt-oss-20b.

| Role | Model | Card | Port (tens) |
|------|--------|------|----------------|
| Extract / summary | Mistral Small 3.2 24B | P150 **#0** | **`:20002`** (`mistral-small-3.2-24b`) |
| Verify (factory) | Llama 3.1 8B | P150 **#1** | `:20003` (`llama-3.1-8b-verify`) |

Optional 3B prescreen (lab): `scripts/serve_llama_32_3b_openai.sh` on `:20001`.

Naming: **3.2** is the Mistral Small generation; **24B** is the parameter count.

## tt-metal bring-up

Dense 24B on **one** Blackhole P150 needs the `ttt_compat` patches (or [tt-metal#68846](https://github.com/tenstorrent/tt-metal/pull/68846) when merged):

```bash
bash ~/tenscuda/scripts/apply_mistral_p150_tt_metal.sh
```

Validated demo: [results/mistral_small_32_p150_PASS_2026-12-04.md](../results/mistral_small_32_p150_PASS_2026-12-04.md) (~101 ms/token decode batch-1).

## RagMD env

Matches `ragmd_graphrag/config.py` on `tens`:

```bash
export EXTRACT_BASE_URL="http://127.0.0.1:20002/v1"
export EXTRACT_MODEL="mistral-small-3.2-24b"
export SUMMARY_BASE_URL="$EXTRACT_BASE_URL"
export SUMMARY_MODEL="$EXTRACT_MODEL"
```

## Serve (checked in)

```bash
bash ~/tenscuda/scripts/serve_ragmd_mistral_24b.sh
# same as ~/ragmd/scripts/serve_mistral_prescreen.sh on tens
```

Override only if needed:

```bash
export RAGMD_MISTRAL_SERVE_CMD='bash ~/ragmd/scripts/serve_mistral_prescreen.sh'
```

Dual-card lab script (3B + extract): [`serve_ragmd_dual_p150.sh`](../scripts/serve_ragmd_dual_p150.sh) — set `EXTRACT_PORT=20002` and `EXTRACT_DEVICE_ID=0` to match production.

## Ops

- Extract health: `curl -s http://127.0.0.1:20002/v1/models`
- Dual P150 / fabric: [DUAL_P150_FABRIC.md](DUAL_P150_FABRIC.md)
- Tune **GraphRAG concurrency** for stability on 24B (measure; do not assume gpt-oss c=2 limits).
- Community lab: [jaxily/tenscuda](https://github.com/jaxily/tenscuda) · upstream PR [#68846](https://github.com/tenstorrent/tt-metal/pull/68846).