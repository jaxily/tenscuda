# gpt-oss concurrency stabilize — `tens` 2026-11-27

Host: **tens** · 1× Blackhole **P150** · container `tt-model-gpt-oss-20b-blackhole-fast-p150`  
API: `http://127.0.0.1:20000/v1` · model `openai/gpt-oss-20b`

## Question

Does **concurrency ≥4** still kill EngineCore (as reported 2026-11-24), and can ragmd keep locked **c=4**?

## Method

Ladder script: [`scripts/gpt_oss_concurrency_ladder.py`](../scripts/gpt_oss_concurrency_ladder.py)

```bash
# on tens
python3 scripts/gpt_oss_concurrency_ladder.py --levels 1,2,4 --max-tokens 64
python3 scripts/gpt_oss_concurrency_ladder.py --levels 1,2,4 --max-tokens 512 --graphrag-prompt
python3 scripts/gpt_oss_concurrency_ladder.py --levels 1,2,4 --max-tokens 4096 --graphrag-prompt
# then 5× wave soak c=4 with ~14k-char prompt / ~5.6k prompt tokens (inline soak → results JSON)
```

## Results

| Test | c=1 | c=2 | c=4 | Engine alive after |
|---|---|---|---|---|
| Short prompt, `max_tokens=64` | OK | OK | OK | Yes |
| GraphRAG-shaped, `max_tokens=512` | OK | OK | OK | Yes |
| GraphRAG-shaped, `max_tokens=4096` | OK | OK | OK | Yes |
| Soak: **5 waves × c=4**, long prompt (~5684 prompt tokens, ~469–530 completion) | — | — | **20/20 OK** | **Yes** |

**Declared `max_stable_concurrency` (this image, these prompts): 4**

Artifacts:

- `results/gpt_oss_concurrency_ladder_short.json`
- `results/gpt_oss_concurrency_ladder_graphrag512.json`
- `results/gpt_oss_concurrency_ladder_graphrag4096.json`
- `results/gpt_oss_concurrency_soak_longprompt.json`

## Docker “unhealthy” is a false positive

Container stayed **Up (unhealthy)** the whole time while `/v1/models` and `/health` on **:20000** returned 200.

| Probe | Result |
|---|---|
| Host `http://127.0.0.1:20000/health` | **200** |
| Host `http://127.0.0.1:20000/v1/models` | **200** |
| In-container healthcheck `http://127.0.0.1:8000/health` | **Connection refused** |
| In-container `http://127.0.0.1:20000/health` | **200** |

`docker inspect` Healthcheck:

```text
CMD-SHELL ... urlopen('http://127.0.0.1:8000/health' ...)
```

Published ports: **20000/tcp → host 20000**; **8000/tcp is null**. The image/profile healthcheck targets the wrong port. FailingStreak was already **65+** while the API served completions.

**Do not** treat Docker `unhealthy` as EngineCore-down. Use host `:20000/health` or `:20000/v1/models` (ragmd watchdog already uses `:20000/health`).

Fix for Tenstorrent/tt-model: change HEALTHCHECK to port **20000** (requires recreate; `docker update` cannot change Healthcheck).

## vs 2026-11-24 note

[GPT_OSS_20B_SPEED_tens_2026-11-24.md](GPT_OSS_20B_SPEED_tens_2026-11-24.md) reported EngineCore death at concurrency ≥4 under GraphRAG. **Not reproduced today** on the live container with ladder + 5-wave soak.

Possible explanations (not proven): different image/build, warmer JIT/traces, GraphRAG multipass + overlapping extract/summary shape not covered by this ladder, or intermittent fault.

## ragmd guidance

- Keep locked **c=4 / batch=4 / summary=1** unless a new crash is captured with logs.
- Gate ticks on **:20000** probes, never on Docker health status alone.
- If EngineCore dies again: save `docker logs` + re-run ladder; file upstream with this wrong-port HEALTHCHECK note attached.

## Reproduce

```bash
ssh tens 'curl -sS http://127.0.0.1:20000/v1/models | head -c 200; echo'
ssh tens 'cd ~/tenscuda && python3 scripts/gpt_oss_concurrency_ladder.py --levels 1,2,4 --max-tokens 64 --out results/gpt_oss_concurrency_ladder_short.json'
```
