#!/usr/bin/env python3
"""Honor MAX_GEN_LEN env in ttt_compat simple_vision_demo (default 500 is too long for 1xP150 bring-up)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

MARKER = "tenscuda: MAX_GEN_LEN from env"


def main() -> int:
    root = Path(os.environ.get("TT_METAL_HOME", "")).expanduser()
    demo = root / "models/ttt_compat/demo/simple_vision_demo.py"
    if not demo.is_file():
        print(f"missing {demo}", file=sys.stderr)
        return 2
    text = demo.read_text()
    if MARKER in text:
        print("demo max_gen_len: already patched")
        return 0

    old = "    max_gen_len: Optional[int] = 500,"
    new = (
        f"    max_gen_len: Optional[int] = int(os.environ.get(\"MAX_GEN_LEN\", \"500\")),  # {MARKER}"
    )
    if old not in text:
        print("demo max_gen_len: site not found — skip", file=sys.stderr)
        return 1
    demo.write_text(text.replace(old, new, 1))
    print(f"OK — {demo} reads MAX_GEN_LEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
