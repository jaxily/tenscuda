#!/usr/bin/env python3
"""Apply tenscuda P150 Llama fleet patches onto a local tt-metal checkout.

Applies Meta→Llama alias, P150 prefill rows (1B/3B/8B/11B), and DRAM readers
(3→2 fallback) — same as upstream jaxily/tt-metal fix/p150-meta-llama-base-name.

Measured on tens (2026-12-01, batch-32):
  8B:  ~1106→1508 agg (default), ~1747 (aggressive)
  1B:  ~+19%, 3B: ~+35%, 11B: ~+57% vs stock (see docs/MODEL_FLEET_TUNE_PLAN.md)

Usage:
  TT_METAL_HOME=~/tt-metal python scripts/apply_tt_metal_p150_patches.py

For A/B matrix modes use apply_tt_metal_p150_patches_selective.py instead.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    if not root.is_dir():
        print("Set TT_METAL_HOME to your tt-metal checkout", file=sys.stderr)
        return 2

    selective = Path(__file__).resolve().parent / "apply_tt_metal_p150_patches_selective.py"
    if not selective.is_file():
        print(f"missing {selective}", file=sys.stderr)
        return 2

    env = {**os.environ, "TT_METAL_HOME": str(root)}
    proc = subprocess.run(
        [sys.executable, str(selective), "--mode", "full"],
        env=env,
    )
    if proc.returncode == 0:
        print("OK — fleet patch applied (full). Rebench: run_llama_small_p150_matrix.sh / run_llama_p150_check_matrix.sh")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())