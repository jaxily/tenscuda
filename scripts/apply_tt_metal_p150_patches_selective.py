#!/usr/bin/env python3
"""Apply or revert Llama-8B P150 patches in isolation (for A/B matrix on tens).

Usage:
  python apply_tt_metal_p150_patches_selective.py --mode none|meta|meta_prefill|full
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path


def _bak(path: Path) -> Path:
    return Path(str(path) + ".bak_tenscuda_p150")


def restore(root: Path, *, use_git: bool = True) -> None:
    import subprocess

    rel = ("models/ttt_compat/tt/common.py", "models/ttt_compat/tt/model_config.py")
    if use_git and (root / ".git").is_dir():
        subprocess.run(["git", "checkout", "--", *rel], cwd=root, check=False)
        print("restored from git HEAD (stock tt-metal)")
        for name in rel:
            p = root / name
            _bak(p).write_bytes(p.read_bytes())
        return
    for name in rel:
        p = root / name
        bak = _bak(p)
        if bak.is_file():
            p.write_bytes(bak.read_bytes())
            print(f"restored {name} from backup")
        else:
            print(f"WARN: no backup for {p}")


def patch_meta(common: Path) -> None:
    text = common.read_text()
    old = (
        r'    match = re.search(r"(.*?\d+[bB])-", model_name)' + "\n"
        "    return match.group(1) if match else model_name"
    )
    # Keep the same source text that lives in common.py (raw regex with \d).
    new = (
        '    match = re.search(r"(.*?\\d+[bB])-", model_name)\n'
        "    name = match.group(1) if match else model_name\n"
        "    # tenscuda: HF checkpoints named Meta-Llama-* must share Llama-* configs\n"
        '    if name.startswith("Meta-Llama-"):\n'
        '        name = name[len("Meta-") :]\n'
        "    return name"
    )
    if "Meta-Llama-" in text and "tenscuda: HF checkpoints" in text:
        print("meta alias already in common.py")
        return
    if old not in text:
        raise SystemExit("common.py pattern missing — run full apply once to create .bak")
    common.write_text(text.replace(old, new, 1))
    print("patched meta → Llama alias")


def patch_prefill(mc: Path) -> None:
    """Add missing single-chip P150 (and P100 for 8B) prefill rows."""
    text = mc.read_text()
    replacements = [
        (
            '"Llama-3.1-8B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, "P150x4": 128},',
            '"Llama-3.1-8B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, '
            '"P100": 32, "P150": 64, "P150x4": 128},',
            "Llama-3.1-8B",
        ),
        # Match N300 scale for small models on one P150 (div1024 → 128K)
        (
            '"Llama-3.2-1B": {"N150": 128, "N300": 128, "T3K": 128, "TG": 128, "P150x4": 128},',
            '"Llama-3.2-1B": {"N150": 128, "N300": 128, "T3K": 128, "TG": 128, '
            '"P150": 128, "P150x4": 128},',
            "Llama-3.2-1B",
        ),
        (
            '"Llama-3.2-3B": {"N150": 8, "N300": 128, "T3K": 128, "TG": 128, "P150x4": 128},',
            '"Llama-3.2-3B": {"N150": 8, "N300": 128, "T3K": 128, "TG": 128, '
            '"P150": 128, "P150x4": 128},',
            "Llama-3.2-3B",
        ),
        # Vision Llama — same miss class as 8B (N150 row exists, no single-chip P150)
        (
            '"Llama-3.2-11B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, "P150x4": 128},',
            '"Llama-3.2-11B": {"N150": 4, "N300": 64, "T3K": 128, "TG": 128, '
            '"P150": 64, "P150x4": 128},',
            "Llama-3.2-11B",
        ),
    ]
    chunk_start = text.find("MAX_PREFILL_CHUNK_SIZES_DIV1024")
    chunk = text[chunk_start : chunk_start + 3500] if chunk_start >= 0 else ""
    changed = False
    for old_row, new_row, label in replacements:
        # Already patched (P150 present on that model's row)
        if label == "Llama-3.1-8B" and '"Llama-3.1-8B"' in chunk and '"P150": 64' in chunk:
            print(f"prefill P150 already present ({label})")
            continue
        if label == "Llama-3.2-1B" and '"Llama-3.2-1B"' in chunk and '"P150": 128' in chunk[
            chunk.find('"Llama-3.2-1B"') : chunk.find('"Llama-3.2-1B"') + 200
        ]:
            print(f"prefill P150 already present ({label})")
            continue
        if label == "Llama-3.2-3B" and '"Llama-3.2-3B"' in chunk and '"P150": 128' in chunk[
            chunk.find('"Llama-3.2-3B"') : chunk.find('"Llama-3.2-3B"') + 200
        ]:
            print(f"prefill P150 already present ({label})")
            continue
        if label == "Llama-3.2-11B" and '"Llama-3.2-11B"' in chunk and '"P150": 64' in chunk[
            chunk.find('"Llama-3.2-11B"') : chunk.find('"Llama-3.2-11B"') + 200
        ]:
            print(f"prefill P150 already present ({label})")
            continue
        if new_row in text:
            print(f"prefill P150 already present ({label})")
            continue
        if old_row not in text:
            # 8B may already be patched to new_row form; small models must still match stock
            if label == "Llama-3.1-8B" and '"P150": 64' in chunk:
                print(f"prefill P150 already present ({label})")
                continue
            raise SystemExit(f"prefill row not found for {label}")
        text = text.replace(old_row, new_row, 1)
        print(f"patched P150 prefill chunk row ({label})")
        changed = True
    if changed:
        mc.write_text(text)


def patch_workers(mc: Path) -> None:
    text = mc.read_text()
    fleet_gate = '_p150_llama = ("Llama-3.1-8B", "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.2-11B")'
    new_w_body = (
        "        # tenscuda: accept Meta-Llama alias; HW caps workers_per_bank at 3\n"
        "        # Include 1B/3B/11B on the same P150 reader path as 8B.\n"
        f"        {fleet_gate}\n"
        "        if self.device_name != \"P150\" or not any(x in self.base_model_name for x in _p150_llama):\n"
        "            return 1\n\n"
        "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
        "            return 1\n\n"
        "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
        "        for num_workers in (3, 2):\n"
        "            if shard_width_tiles % num_workers == 0:\n"
        "                return num_workers\n"
        "        return 1"
    )
    if fleet_gate in text and "for num_workers in (3, 2):" in text:
        print("dram workers already patched for 1B/3B/8B/11B fleet")
        return

    # Upgrade prior tenscuda workers patches → full fleet (incl. 11B)
    old_fleet_no_11b = (
        "        # tenscuda: accept Meta-Llama alias; HW caps workers_per_bank at 3\n"
        "        # Include 1B/3B preview models on the same P150 reader path as 8B.\n"
        '        _p150_llama = ("Llama-3.1-8B", "Llama-3.2-1B", "Llama-3.2-3B")\n'
        "        if self.device_name != \"P150\" or not any(x in self.base_model_name for x in _p150_llama):\n"
        "            return 1\n\n"
        "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
        "            return 1\n\n"
        "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
        "        for num_workers in (3, 2):\n"
        "            if shard_width_tiles % num_workers == 0:\n"
        "                return num_workers\n"
        "        return 1"
    )
    if old_fleet_no_11b in text:
        mc.write_text(text.replace(old_fleet_no_11b, new_w_body, 1))
        print("upgraded dram workers gate to include Llama-3.2-11B")
        return

    old_8b_only = (
        "        # tenscuda: accept Meta-Llama alias; HW caps workers_per_bank at 3\n"
        '        if "Llama-3.1-8B" not in self.base_model_name or self.device_name != "P150":\n'
        "            return 1\n\n"
        "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
        "            return 1\n\n"
        "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
        "        for num_workers in (3, 2):\n"
        "            if shard_width_tiles % num_workers == 0:\n"
        "                return num_workers\n"
        "        return 1"
    )
    if old_8b_only in text:
        mc.write_text(text.replace(old_8b_only, new_w_body, 1))
        print("upgraded dram workers gate to 1B/3B/8B/11B fleet")
        return

    old_w = (
        '        if self.base_model_name != "Llama-3.1-8B" or self.device_name != "P150":\n'
        "            return 1\n\n"
        "        if tensor_group not in (TensorGroup.FF1_FF3, TensorGroup.FF2, TensorGroup.WQKV, TensorGroup.WO):\n"
        "            return 1\n\n"
        "        num_workers = 2\n"
        "        shard_width_tiles = math.ceil(n / (ttnn.TILE_SIZE * self.dram_grid_size.x))\n"
        "        return num_workers if shard_width_tiles % num_workers == 0 else 1"
    )
    if old_w not in text:
        alt = '        if "Llama-3.1-8B" not in self.base_model_name or self.device_name != "P150":'
        if alt in text or "_p150_llama" in text:
            print("WARN: workers block already non-stock; skip workers patch")
            return
        raise SystemExit("dram workers pattern not found")
    mc.write_text(text.replace(old_w, new_w_body, 1))
    print("patched dram workers 3→2 for 1B/3B/8B/11B fleet")


def probe_base_name(root: Path) -> str:
    sys.path.insert(0, str(root))
    from models.ttt_compat.tt.common import get_base_model_name  # noqa: PLC0415

    return get_base_model_name("unsloth/Meta-Llama-3.1-8B-Instruct")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=("none", "meta", "meta_prefill", "full"),
        help="none=stock backup; meta=alias only; meta_prefill=+P150 chunk; full=+DRAM workers",
    )
    args = p.parse_args()
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    if not root.is_dir():
        print("TT_METAL_HOME required", file=sys.stderr)
        return 2
    common = root / "models/ttt_compat/tt/common.py"
    mc = root / "models/ttt_compat/tt/model_config.py"
    for path in (common, mc):
        bak = _bak(path)
        if not bak.exists() and path.exists():
            bak.write_bytes(path.read_bytes())
            print(f"created backup {bak.name}")

    restore(root)
    if args.mode == "none":
        pass
    elif args.mode == "meta":
        patch_meta(common)
    elif args.mode == "meta_prefill":
        patch_meta(common)
        patch_prefill(mc)
    elif args.mode == "full":
        patch_meta(common)
        patch_prefill(mc)
        patch_workers(mc)

    name = probe_base_name(root)
    print(f"probe get_base_model_name(Meta-Llama-8B-Instruct) => {name!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())