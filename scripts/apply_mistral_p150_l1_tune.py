#!/usr/bin/env python3
"""P150 L1 tune for Mistral-Small-3.1/3.2-24B MLP (prefill + decode).

Symptoms (1xP150):
  Prefill: dataflow buffers ~1.79MiB > L1 max 1.57MiB during FF1 @ seq=128
  Decode:  L1 buffer @ 1443584 clashes with static CB region ending @ 1501120
           on core range [0-0 - 7-9] during first decode FF1

Cause: prefill matmul_config in0_block_w ~40 for dim=5120 @ 8x4; decode
dram_decode_in0_block_w floors at per_core_k (~5) which still overflows.

Fix: force small in0_block_w for Mistral-Small on P150 for prefill MLP and
decode DRAM-sharded matmuls. Prefer performance (BFP4 FF1/FF3) on 1xP150.

Usage:
  TT_METAL_HOME=~/tt-metal python scripts/apply_mistral_p150_l1_tune.py
  TT_METAL_HOME=~/tt-metal IN0_BLOCK_W=2 DECODE_IN0_BLOCK_W=1 \\
    python scripts/apply_mistral_p150_l1_tune.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

MARKER = "tenscuda: Mistral-Small P150 L1 in0_block_w"
DECODE_MARKER = "tenscuda: Mistral-Small P150 decode in0_block_w"


def _patch_ff1_3(text: str, in0: int) -> tuple[str, bool]:
    if MARKER in text and f"in0_block_w={in0}" in text.split(MARKER, 1)[1][:400]:
        print(f"ff1/3: already patched with in0_block_w={in0}")
        return text, False

    old = """                in0_block_w=(
                    4
                    if (
                        (self.device_name == "N150" and self.base_model_name in ("Llama-3.1-8B", "Llama-Krikri-8B"))
                        or (self.device_name == "P100" and self.base_model_name == "Llama-3.1-8B")
                    )
                    and seq_len >= self.prefill_len_cutoff
                    else None
                ),"""

    new = f"""                # {MARKER}
                # Default divisor for dim=5120 @ 8x4 is ~40 and overflows L1 CBs
                # (~1.79MiB > 1.57MiB) on Mistral-Small-24B seq=128 prefill.
                in0_block_w=(
                    {in0}
                    if (
                        self.device_name == "P150"
                        and "Mistral-Small-3." in self.base_model_name
                        and "24B" in self.base_model_name
                    )
                    else (
                        4
                        if (
                            (self.device_name == "N150" and self.base_model_name in ("Llama-3.1-8B", "Llama-Krikri-8B"))
                            or (self.device_name == "P100" and self.base_model_name == "Llama-3.1-8B")
                        )
                        and seq_len >= self.prefill_len_cutoff
                        else None
                    )
                ),"""

    # Idempotent replace of a prior tenscuda Mistral block back to stock+new
    if MARKER in text:
        # Replace from marker comment through the closing ), of in0_block_w
        start = text.find(f"                # {MARKER}")
        if start < 0:
            raise SystemExit("marker present but site not found")
        # find the old llama-only block end after marker — rewrite whole in0_block_w expr
        # Fall through: strip previous patched version by matching from marker to next per_core_N
        end = text.find("                per_core_N=(", start)
        if end < 0:
            raise SystemExit("could not find per_core_N after marker")
        # include a leading '# N150/Llama...' comment if present just before marker
        comment = text.rfind("                # N150/Llama 8B:", 0, start)
        if comment >= 0 and start - comment < 500:
            start = comment
        text = text[:start] + new + "\n" + text[end:]
        print(f"ff1/3: refreshed Mistral P150 in0_block_w={in0}")
        return text, True

    if old not in text:
        raise SystemExit("ff1/3 in0_block_w llama site not found — model_config drifted")
    text = text.replace(old, new, 1)
    print(f"ff1/3: patched Mistral P150 in0_block_w={in0}")
    return text, True


def _patch_ff2(text: str, in0: int) -> tuple[str, bool]:
    """Force small in0_block_w on FF2 prefill matmul_config for Mistral P150."""
    marker2 = "tenscuda: Mistral-Small P150 FF2 in0_block_w"
    if marker2 in text:
        print("ff2: already patched")
        return text, False

    old = """            else:
                return self.matmul_config(
                    m=min(seq_len, self.prefill_len_cutoff),  # 512 if BH, 1024 if WH
                    k=self.hidden_dim // (self.cluster_shape[1] if self.is_galaxy else 1),
                    n=self.dim,
                    grid_size=self.mlp2_grid(seq_len),
                    per_core_N=(
                        math.ceil(self.dim / (ttnn.TILE_SIZE * self.dram_shard_grid_width))
                        if not self.is_galaxy
                        else None
                    ),
                )
        else:
            raise ValueError(f"Invalid mode: {mode}")

    @lru_cache(maxsize=None)
    def get_mlp_ff1_3_mem_config(self, mode: Mode, prefetcher: Prefetcher = None):"""

    # Note: get_mlp_ff2 comes BEFORE get_mlp_ff1_3_mem_config; the raise ValueError is end of ff2.
    # Find unique site inside get_mlp_ff2_prg_config prefill branch.
    old_ff2 = """            else:
                return self.matmul_config(
                    m=min(seq_len, self.prefill_len_cutoff),  # 512 if BH, 1024 if WH
                    k=self.hidden_dim // (self.cluster_shape[1] if self.is_galaxy else 1),
                    n=self.dim,
                    grid_size=self.mlp2_grid(seq_len),
                    per_core_N=(
                        math.ceil(self.dim / (ttnn.TILE_SIZE * self.dram_shard_grid_width))
                        if not self.is_galaxy
                        else None
                    ),
                )
        else:
            raise ValueError(f"Invalid mode: {mode}")

    @lru_cache(maxsize=None)
    def get_mlp_ff1_3_mem_config"""

    new_ff2 = f"""            else:
                return self.matmul_config(
                    m=min(seq_len, self.prefill_len_cutoff),  # 512 if BH, 1024 if WH
                    k=self.hidden_dim // (self.cluster_shape[1] if self.is_galaxy else 1),
                    n=self.dim,
                    grid_size=self.mlp2_grid(seq_len),
                    # {marker2}
                    in0_block_w=(
                        {in0}
                        if (
                            self.device_name == "P150"
                            and "Mistral-Small-3." in self.base_model_name
                            and "24B" in self.base_model_name
                        )
                        else None
                    ),
                    per_core_N=(
                        math.ceil(self.dim / (ttnn.TILE_SIZE * self.dram_shard_grid_width))
                        if not self.is_galaxy
                        else None
                    ),
                )
        else:
            raise ValueError(f"Invalid mode: {{mode}}")

    @lru_cache(maxsize=None)
    def get_mlp_ff1_3_mem_config"""

    # Fix double-brace mistake - I used {{mode}} incorrectly
    new_ff2 = new_ff2.replace("{{mode}}", "{mode}")

    if old_ff2 not in text:
        print("ff2: WARN site not found — skip")
        return text, False
    text = text.replace(old_ff2, new_ff2, 1)
    print(f"ff2: patched Mistral P150 in0_block_w={in0}")
    return text, True


def _patch_default_optimizations(text: str) -> tuple[str, bool]:
    """Prefer performance mode for Mistral-Small on P150 (BFP4 FF1/FF3)."""
    marker = "tenscuda: Mistral-Small P150 default performance opts"
    if marker in text:
        print("opts: already patched")
        return text, False

    old = """        if self.optimizations is None:
            self.optimizations = DecodersPrecision.accuracy(num_decoders=self.n_layers, model_name=self.model_name)"""

    new = f"""        if self.optimizations is None:
            # {marker}
            if (
                self.device_name == "P150"
                and "Mistral-Small-3." in self.base_model_name
                and "24B" in self.base_model_name
            ):
                logger.info(
                    "Using DecodersPrecision.performance for Mistral-Small-24B on P150 "
                    "(BFP4 FF1/FF3) to ease L1 during prefill"
                )
                self.optimizations = DecodersPrecision.performance(
                    num_decoders=self.n_layers, model_name=self.model_name
                )
            else:
                self.optimizations = DecodersPrecision.accuracy(
                    num_decoders=self.n_layers, model_name=self.model_name
                )"""

    if old not in text:
        print("opts: WARN default optimizations site not found — skip")
        return text, False
    text = text.replace(old, new, 1)
    print("opts: P150 Mistral defaults to performance")
    return text, True


def _patch_prg_config_128(text: str, in0: int) -> tuple[str, bool]:
    """Also shrink Mixtral-era PREFILL_MLP_W*_PRG_CONFIG_128 in0 if still referenced."""
    marker = "tenscuda: shrink PREFILL_MLP_*_128 in0 for L1"
    if marker in text:
        print("prg128: already patched")
        return text, False

    # Only tighten if currently in0_block_w=1 already — leave as-is (already minimal).
    # Nothing to do; those configs already use in0_block_w=1.
    print("prg128: stock in0_block_w=1 already minimal — skip")
    return text, False


def _is_mistral_p150_expr() -> str:
    return (
        'self.device_name == "P150"\n'
        '                        and "Mistral-Small-3." in self.base_model_name\n'
        '                        and "24B" in self.base_model_name'
    )


def _patch_decode_in0(text: str, decode_in0: int) -> tuple[str, bool]:
    """Cap DRAM-sharded decode in0_block_w for Mistral-Small on P150.

    Stock floors at per_core_k (~5 for dim=5120 @ 32 cores). That CB footprint
    overlaps live L1 activations (~56KiB clash) on the first decode FF1.
    """
    if DECODE_MARKER in text and f"return {decode_in0}" in text.split(DECODE_MARKER, 1)[1][:300]:
        print(f"decode_in0: already patched with {decode_in0}")
        return text, False

    old = """        for bw in range(min(16, k_tiles), base, -1):
            if k_tiles % bw:
                continue
            if per_core_k % bw and bw % per_core_k:
                continue
            if bw * per_worker_n > HOP_IN_WEIGHT_TILES:
                continue
            if bw * per_worker_n <= l1_budget_tiles:
                return bw
        return base

    def dram_shard_core_grid_for_k(self, k: int) -> Tuple[int, int]:"""

    new = f"""        for bw in range(min(16, k_tiles), base, -1):
            if k_tiles % bw:
                continue
            if per_core_k % bw and bw % per_core_k:
                continue
            if bw * per_worker_n > HOP_IN_WEIGHT_TILES:
                continue
            if bw * per_worker_n <= l1_budget_tiles:
                # {DECODE_MARKER}
                if (
                    {_is_mistral_p150_expr()}
                ):
                    return min(bw, {decode_in0})
                return bw
        # {DECODE_MARKER}
        if (
            {_is_mistral_p150_expr()}
        ):
            return min(base, {decode_in0})
        return base

    def dram_shard_core_grid_for_k(self, k: int) -> Tuple[int, int]:"""

    if DECODE_MARKER in text:
        # Refresh: replace from first decode marker through return base before dram_shard_core_grid_for_k
        start = text.find(f"                # {DECODE_MARKER}")
        if start < 0:
            start = text.find(f"        # {DECODE_MARKER}")
        # Prefer rewriting the whole for-loop tail from the stock for-loop
        start = text.find("        for bw in range(min(16, k_tiles), base, -1):")
        end = text.find("    def dram_shard_core_grid_for_k(self, k: int) -> Tuple[int, int]:", start)
        if start < 0 or end < 0:
            raise SystemExit("decode_in0: could not refresh existing patch")
        text = text[:start] + new.split("    def dram_shard_core_grid_for_k", 1)[0] + text[end:]
        print(f"decode_in0: refreshed Mistral P150 cap={decode_in0}")
        return text, True

    if old not in text:
        raise SystemExit("decode_in0: dram_decode_in0_block_w tail not found — model_config drifted")
    text = text.replace(old, new, 1)
    print(f"decode_in0: patched Mistral P150 cap={decode_in0}")
    return text, True


def _patch_decode_mlp_dram_out(text: str) -> tuple[str, bool]:
    """Optional: park decode FF1/FF3/FF2 outputs in DRAM for Mistral P150.

    Controlled by MISTRAL_DECODE_DRAM_OUT=1. Keeps activations off the CB
    collision window when in0 alone is not enough.
    """
    marker = "tenscuda: Mistral-Small P150 decode MLP → DRAM"
    if marker in text:
        print("decode_dram_out: already patched")
        return text, False
    if os.environ.get("MISTRAL_DECODE_DRAM_OUT", "0") not in ("1", "true", "TRUE", "yes"):
        print("decode_dram_out: skipped (set MISTRAL_DECODE_DRAM_OUT=1 to enable)")
        return text, False

    old_ff1 = """            else:
                return ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        elif mode == Mode.PREFILL:
            return ttnn.DRAM_MEMORY_CONFIG
        else:
            raise ValueError(f"Invalid mode: {mode}")

    @lru_cache(maxsize=None)
    def get_mlp_ff2_mem_config(self, mode: Mode, prefetcher: Prefetcher = None):"""

    # Only rewrite the non-prefetcher decode arm inside get_mlp_ff1_3_mem_config.
    # Match uniquely via the following get_mlp_ff2_mem_config def.
    if old_ff1 not in text:
        print("decode_dram_out: WARN ff1_3 mem_config site not found — skip")
        return text, False

    new_ff1 = f"""            else:
                # {marker}
                if (
                    self.device_name == "P150"
                    and "Mistral-Small-3." in self.base_model_name
                    and "24B" in self.base_model_name
                ):
                    return ttnn.DRAM_MEMORY_CONFIG
                return ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        elif mode == Mode.PREFILL:
            return ttnn.DRAM_MEMORY_CONFIG
        else:
            raise ValueError(f"Invalid mode: {{mode}}")

    @lru_cache(maxsize=None)
    def get_mlp_ff2_mem_config(self, mode: Mode, prefetcher: Prefetcher = None):"""
    new_ff1 = new_ff1.replace("{{mode}}", "{mode}")

    text = text.replace(old_ff1, new_ff1, 1)

    # Also FF2 decode out → DRAM (same pressure after silu*w3)
    old_ff2 = """            else:
                return ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        elif mode == Mode.PREFILL:
            return ttnn.DRAM_MEMORY_CONFIG
        else:
            raise ValueError(f"Invalid mode: {mode}")

    # NOTE: Cannot use @lru_cache here because tensor parameter would cause memory leak"""

    if old_ff2 in text:
        new_ff2 = f"""            else:
                # {marker} (ff2)
                if (
                    self.device_name == "P150"
                    and "Mistral-Small-3." in self.base_model_name
                    and "24B" in self.base_model_name
                ):
                    return ttnn.DRAM_MEMORY_CONFIG
                return ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        elif mode == Mode.PREFILL:
            return ttnn.DRAM_MEMORY_CONFIG
        else:
            raise ValueError(f"Invalid mode: {{mode}}")

    # NOTE: Cannot use @lru_cache here because tensor parameter would cause memory leak"""
        new_ff2 = new_ff2.replace("{{mode}}", "{mode}")
        text = text.replace(old_ff2, new_ff2, 1)
        print("decode_dram_out: FF1/FF3+FF2 decode → DRAM for Mistral P150")
    else:
        print("decode_dram_out: FF1/FF3 → DRAM; FF2 site missed")
    return text, True


def main() -> int:
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    if not root.is_dir():
        print("Set TT_METAL_HOME", file=sys.stderr)
        return 2
    mc = root / "models/ttt_compat/tt/model_config.py"
    if not mc.is_file():
        print(f"missing {mc}", file=sys.stderr)
        return 2

    in0 = int(os.environ.get("IN0_BLOCK_W", "2"))
    decode_in0 = int(os.environ.get("DECODE_IN0_BLOCK_W", "1"))
    if in0 not in (1, 2, 4, 8):
        print(f"IN0_BLOCK_W={in0} unusual; continuing anyway")
    if decode_in0 not in (1, 2, 4, 5):
        print(f"DECODE_IN0_BLOCK_W={decode_in0} unusual; continuing anyway")

    bak = mc.with_suffix(mc.suffix + ".bak_mistral_l1")
    text = mc.read_text()
    if not bak.exists():
        bak.write_text(text)
        print(f"backup → {bak}")

    text, _ = _patch_ff1_3(text, in0)
    text, _ = _patch_ff2(text, in0)
    text, _ = _patch_default_optimizations(text)
    text, _ = _patch_prg_config_128(text, in0)
    text, _ = _patch_decode_in0(text, decode_in0)
    text, _ = _patch_decode_mlp_dram_out(text)
    mc.write_text(text)
    print(f"OK — wrote {mc} (IN0_BLOCK_W={in0} DECODE_IN0_BLOCK_W={decode_in0})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
