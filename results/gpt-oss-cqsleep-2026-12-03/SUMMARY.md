# gpt-oss-20b CQ sleep50, c=2 on card 1 :20000

Same prompt, 10 requests of 512 tokens, concurrency 2. Image
`tt-model/gpt-oss-20b-fast:1773301189d9-dp-cqsleep` (b6092c33a6dc), lib sha
`834f4062289590711ff23b75ef40d1812febab23fecce5b6f25da5abe6c7ba50`.
Built with gcc-12 inside the gpt-oss image (glibc 2.35). The earlier
`...-cqsleep50` tag used a host-built lib and does not load (GLIBC_2.38).

| Metric | Stock | Patched sleep50 |
| --- | ---: | ---: |
| Aggregate completion tok/s | 64.49 | 64.43 (−0.1%) |
| EngineCore CPU, median | 296.9% | 209.9% (−87 points, about 0.9 core, −29%) |
| EngineCore CPU, mean | 290.8% | 205.0% |
| k10temp, median | 95.4°C | 91.6°C (about 4°C cooler) |
| k10temp, peak | 95.9°C | 94.8°C |
| Good completions | 10/10 | 10/10 |

Llama-3.1-8B light-load A/B (host-patched lib, same backoff): EngineCore ~157% → ~74% (−53%), tok/s 49.44 → 49.56 (flat).

Live after Jake approved the swap (1:42 PM PT, 3 Dec 2026, America/Los_Angeles): `/v1/models` 200, clean completion, patched lib sha confirmed, idle EngineCore ~0.2–0.4%. A short c=2 check (4 × 256 tokens) again showed EngineCore median 209.9% CPU and 62.7 tok/s. The factory extract loop had gone to sleep for 900s at 1:41 PM PT (`llm_unavailable`) because gpt-oss was still warming.
