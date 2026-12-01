#!/usr/bin/env python3
"""Apply tenscuda P150 Llama-8B source patches onto a local tt-metal checkout.

Measured on tens (2026-12-01):
  aggressive BFP4/LOFI: 1345 → **1747** aggregate tok/s
  default performance:  1106 → **1508** aggregate tok/s

Patches:
  1) get_base_model_name: Meta-Llama-* → Llama-* (unlocks P150 dual/triple DRAM
     readers, prefill chunk table, batched-prefill disable, …)
  2) MAX_PREFILL_CHUNK: add P150/P100 for Llama-3.1-8B (64K / 32K)
  3) get_dram_sharded_matmul_num_workers: try 3 then 2 readers (HW cap is 3)

Optional / experimental (NOT required for the 1747 win):
  - DRAM prefetcher L1/ring unlock + 1-chip AG skip — still hits global-CB
    core-grid mismatch on single P150 at ring=64; left out of this applicator.

Usage:
  TT_METAL_HOME=~/tt-metal python scripts/apply_tt_metal_p150_patches.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    if not root.is_dir():
        print("Set TT_METAL_HOME to your tt-metal checkout", file=sys.stderr)
        return 2

    common = root / "models/ttt_compat/tt/common.py"
    mc = root / "models/ttt_compat/tt/model_config.py"
    for p in (common, mc):
        if not p.is_file():
            print(f"missing {p}", file=sys.stderr)
            return 2
        bak = Path(str(p) + ".bak_tenscuda_p150")
        if not bak.exists():
            bak.write_bytes(p.read_bytes())
            print(f"backed up {p.name}")

    # --- 1) Meta-Llama → Llama ---
    text = common.read_text()
    marker = "tenscuda: HF checkpoints named Meta-Llama"
    if marker in text:
        print("common.py already patched")
    else:
        old = (
            "    match = re.search(r\"(.*?\d+[bB])-\", model_name)\n"
            "    return match.group(1) if match else model_name"
        )
        new = (
            "    match = re.search(r\"(.*?\d+[bB])-\", model_name)\n"
            "    name = match.group(1) if match else model_name\n"
            "    # tenscuda: HF checkpoints named Meta-Llama-* must share Llama-* configs\n"
            "    if name.startswith(\"Meta-Llama-\"):\n"
            "        name = name[len(\"Meta-\") :]\n"
            "    return name"
        )
        if old not in text:
            print("ERROR: get_base_model_name return pattern not found", file=sys.stderr)
            return 1
        common.write_text(text.replace(old, new, 1))
        print("patched get_base_model_name Meta-Llama → Llama")

    text = mc.read_text()

    # --- 2) P150 prefill chunk ---
    old_row = '"Llama-3.1-8B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, "P150x4": 128},'
    new_row = (
        '"Llama-3.1-8B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, '
        '"P100": 32, "P150": 64, "P150x4": 128},'
    )
    if '"P150": 64, "P150x4": 128}' in text and "Llama-3.1-8B" in text:
        # already has P150 entry somewhere in that row
        if new_row in text or (
            '"Llama-3.1-8B":' in text and '"P150": 64' in text[text.find("MAX_PREFILL_CHUNK_SIZES_DIV1024") :]
        ):
            print("MAX_PREFILL P150 already present")
        elif old_row in text:
            mc.write_text(text.replace(old_row, new_row, 1))
            text = mc.read_text()
            print("patched MAX_PREFILL P150 for Llama-3.1-8B")
        else:
            print("WARN: Llama-3.1-8B prefill row shape unexpected; skip")
    elif old_row in text:
        mc.write_text(text.replace(old_row, new_row, 1))
        text = mc.read_text()
        print("patched MAX_PREFILL P150 for Llama-3.1-8B")
    else:
        print("WARN: Llama-3.1-8B prefill row not found; skip")

    # --- 3) DRAM readers 3 then 2 ---
    text = mc.read_text()
    if "tenscuda: hardware caps workers_per_bank at 3" in text or "for num_workers in (3, 2):" in text:
        print("dram workers already patched")
    else:
        old_w = (
            "        if self.base_model_name != \"Llama-3.1-8B\" or self.device_name != \"P150\":\n"
            "            return 1\n\n"
            "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
            "            return 1\n\n"
            "        num_workers = 2\n"
            "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
            "        return num_workers if shard_width_tiles % num_workers == 0 else 1"
        )
        new_w = (
            "        # tenscuda: accept Meta-Llama alias; HW caps workers_per_bank at 3\n"
            "        if \"Llama-3.1-8B\" not in self.base_model_name or self.device_name != \"P150\":\n"
            "            return 1\n\n"
            "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
            "            return 1\n\n"
            "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
            "        for num_workers in (3, 2):\n"
            "            if shard_width_tiles % num_workers == 0:\n"
            "                return num_workers\n"
            "        return 1"
        )
        if old_w not in text:
            print("ERROR: get_dram_sharded_matmul_num_workers body not found", file=sys.stderr)
            return 1
        mc.write_text(text.replace(old_w, new_w, 1))
        print("patched dram workers → try 3 then 2")

    print("OK — rebench: bash scripts/run_tt_speed_showcase.sh --aggressive --skip-offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
