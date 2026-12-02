#!/usr/bin/env python3
from pathlib import Path
import re

p = Path("/home/jake/src/llama-tt/runs/2026-12-01/STATUS.md")
text = p.read_text()

new_sec = """## Device KV attempt (2026-12-01 morning)

**Working path:** drop `-nkvo`, keep `-fa on` (Flash Attention runs on CPU; Metalium declines FA).

Fixes landed in `ggml-metalium.cpp`:

1. **`can_set_rows` enabled** for F32→F16/BF16/F32 contiguous-rows KV writes (capability check only; buffers may be unset at reserve).
2. **`SET_ROWS` writes the ROOT buffer** — `set_tensor` silently no-ops `view_src` (reshape/flatten). Host round-trip resolves `view_src` and uploads the root.
3. **KV `get_k`/`get_v` packed views** — when `ne[2]=n_kv` but `nb[3]` still spans full `kv_size`, use `ggml_is_contiguously_allocated` row-slice + reshape (old code required `ggml_is_contiguous` and fell into broken `step=0` TT slices). Strided views host-materialize instead of slicing with `step=0`.

### Results (SmolLM2-135M Q8, greedy Paris, `-c 512 -fit off`)

| Config | Decode | Text |
|--------|--------|------|
| `-nkvo -fa on` | ~69 t/s | Paris (reference) |
| **device KV `-fa on`** | **~18 t/s** | **Paris (coherent)** |
| device KV, FA auto→off (Metalium softmax) | ~18 t/s | still garbage (`isudiushed`) |

Notes:

- Device KV is still **slower** than `-nkvo` today: SET_ROWS host round-trips the full cache; FA is on CPU so K/V are copied back for attention.
- Without `-fa on`, Metalium softmax/permute attention over device KV still diverges — next bug to chase.
- TRACE + device KV aborted in this pass; leave TRACE on `-nkvo` for now.

"""

if "## Device KV attempt" in text:
    text = re.sub(r"## Device KV attempt.*?(?=\n## |\Z)", new_sec, text, count=1, flags=re.S)
else:
    text += "\n" + new_sec

text = text.replace(
    "6. **`SET_ROWS`** — still **declined** (`can_set_rows` → false). Idx refresh + multi-row prototype in tree; device KV writes verify but greedy decode diverges vs `-nkvo`. Keep **`-nkvo`**.",
    "6. **`SET_ROWS`** — **enabled** with root-buffer writes + packed KV view realize. Use **`-fa on`** without `-nkvo` for coherent device KV (see Device KV section). Metalium-softmax path without FA still diverges.",
)

p.write_text(text)
print("STATUS updated")
