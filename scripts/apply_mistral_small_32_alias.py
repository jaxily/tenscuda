#!/usr/bin/env python3
"""Alias Mistral-Small-3.2-24B onto the existing tt-metal 3.1 multimodal path.

Mistral Small 3.2 is a minor instruct update of 3.1 (same dense Mistral3 layout).
tt-metal on tens only keys configs / demos on Mistral-Small-3.1-24B*; this patch:

  1. Maps base name 3.2 → 3.1 in get_base_model_name
  2. Accepts 3.2 in multimodal string checks
  3. Adds a single-chip P150 prefill-chunk row (same as N150)

Usage (on tens):
  TT_METAL_HOME=~/tt-metal python scripts/apply_mistral_small_32_alias.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _patch_common(common: Path) -> None:
    text = common.read_text()
    marker = "tenscuda: Mistral-Small-3.2 → 3.1"
    if marker in text:
        print("common.py: 3.2 alias already present")
        return

    # Prefer inserting after the Meta-Llama alias block (already applied on tens).
    meta_block = (
        '    if name.startswith("Meta-Llama-"):\n'
        '        name = name[len("Meta-") :]\n'
        "    return name"
    )
    meta_with_mistral = (
        '    if name.startswith("Meta-Llama-"):\n'
        '        name = name[len("Meta-") :]\n'
        f"    # {marker} (same TT multimodal path)\n"
        '    if name == "Mistral-Small-3.2-24B":\n'
        '        name = "Mistral-Small-3.1-24B"\n'
        "    return name"
    )
    if meta_block in text:
        common.write_text(text.replace(meta_block, meta_with_mistral, 1))
        print("common.py: added 3.2→3.1 after Meta-Llama alias")
        return

    old = (
        '    match = re.search(r"(.*?\\d+[bB])-", model_name)\n'
        "    return match.group(1) if match else model_name"
    )
    # File may store a single-escaped regex; try both forms.
    candidates = [
        old,
        "    match = re.search(r\"(.*?\d+[bB])-\", model_name)\n"
        "    return match.group(1) if match else model_name",
    ]
    new = (
        '    match = re.search(r"(.*?\\d+[bB])-", model_name)\n'
        "    name = match.group(1) if match else model_name\n"
        f"    # {marker} (same TT multimodal path)\n"
        '    if name == "Mistral-Small-3.2-24B":\n'
        '        name = "Mistral-Small-3.1-24B"\n'
        "    return name"
    )
    for cand in candidates:
        if cand in text:
            common.write_text(text.replace(cand, new, 1))
            print("common.py: added 3.2→3.1 alias")
            return
    raise SystemExit(f"common.py: could not find get_base_model_name return site in {common}")


def _patch_model_config(mc: Path) -> None:
    text = mc.read_text()
    changed = False

    old_row = (
        '"Mistral-Small-3.1-24B": {"N150": 8, "N300": 128, "T3K": 128, "TG": 128, "P150x4": 128},'
    )
    new_row = (
        '"Mistral-Small-3.1-24B": {"N150": 8, "N300": 128, "T3K": 128, "TG": 128, '
        '"P150": 8, "P150x4": 128},'
    )
    if '"P150": 8' in text and "Mistral-Small-3.1-24B" in text and '"P150": 8, "P150x4": 128' in text:
        print("model_config.py: P150 prefill row already present")
    elif old_row in text:
        text = text.replace(old_row, new_row, 1)
        changed = True
        print("model_config.py: added P150 prefill chunk for Mistral-Small-3.1-24B")
    else:
        print("model_config.py: WARN — Mistral prefill row not found (skip)")

    # Broaden exact Instruct-2503 checks so 3.2 HF ids hit the same branches.
    replacements = [
        (
            '"Mistral-Small-3.1-24B-Instruct-2503" in self.model_name',
            '("Mistral-Small-3.1-24B-Instruct-2503" in self.model_name '
            'or "Mistral-Small-3.2-24B-Instruct-2506" in self.model_name)',
        ),
        (
            '"Mistral-Small-3.1-24B" in self.model_name',
            '("Mistral-Small-3.1-24B" in self.model_name '
            'or "Mistral-Small-3.2-24B" in self.model_name)',
        ),
    ]
    for old, new in replacements:
        if old not in text:
            continue
        if new in text:
            continue
        count = text.count(old)
        text = text.replace(old, new)
        changed = True
        print(f"model_config.py: broadened check ({count}×): {old[:48]}…")

    # Fallback tokenizer / LOCAL_HF_PARAMS: keep 3.1 as the keyed name (via base alias).
    # Also accept 3.2 in the HF id map used when CKPT is missing.
    old_map = (
        '"Mistral-Small-3.1-24B": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",'
    )
    new_map = (
        '"Mistral-Small-3.1-24B": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",\n'
        '            "Mistral-Small-3.2-24B": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",'
    )
    if '"Mistral-Small-3.2-24B":' in text:
        print("model_config.py: 3.2 LOCAL_HF_PARAMS already present")
    elif old_map in text:
        text = text.replace(old_map, new_map, 1)
        changed = True
        print("model_config.py: added 3.2 LOCAL_HF_PARAMS entry")

    if changed:
        mc.write_text(text)


def _patch_vision_demo(demo: Path) -> None:
    if not demo.is_file():
        print(f"simple_vision_demo.py missing at {demo} — skip")
        return
    text = demo.read_text()
    marker = "tenscuda: treat 3.2 as 3.1"
    if marker in text:
        print("simple_vision_demo.py: already patched")
        return
    old = '_MISTRAL_SMALL_31_24B_BASE = "Mistral-Small-3.1-24B"'
    if old not in text:
        print("simple_vision_demo.py: WARN — base const not found")
        return
    # After alias, get_base_model_name already returns 3.1; keep const as-is.
    # Only document that HF_MODEL may be the 3.2 id.
    insert = (
        old
        + f"\n# {marker}: set HF_MODEL=mistralai/Mistral-Small-3.2-24B-Instruct-2506; "
        "common.get_base_model_name maps it to 3.1"
    )
    demo.write_text(text.replace(old, insert, 1))
    print("simple_vision_demo.py: noted 3.2 HF id support")


def main() -> int:
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    if not root.is_dir():
        print("Set TT_METAL_HOME to your tt-metal checkout", file=sys.stderr)
        return 2

    common = root / "models/ttt_compat/tt/common.py"
    mc = root / "models/ttt_compat/tt/model_config.py"
    demo = root / "models/ttt_compat/demo/simple_vision_demo.py"
    for p in (common, mc):
        if not p.is_file():
            print(f"missing {p}", file=sys.stderr)
            return 2

    _patch_common(common)
    _patch_model_config(mc)
    _patch_vision_demo(demo)

    # Probe
    sys.path.insert(0, str(root))
    from models.ttt_compat.tt.common import get_base_model_name  # noqa: E402

    # Demos pass the HF id tail (after org/), not the full repo path.
    got = get_base_model_name("Mistral-Small-3.2-24B-Instruct-2506")
    print(f"probe get_base_model_name(3.2 tail) => {got!r}")
    if got != "Mistral-Small-3.1-24B":
        print("ERROR: alias did not take effect", file=sys.stderr)
        return 1
    print("OK — Mistral Small 3.2 aliased to 3.1 TT path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
