#!/usr/bin/env python3
"""Apply CQ wait spin-then-sleep to cq_backing or system_memory_manager."""
from __future__ import annotations

import re
import sys
from pathlib import Path

SNIPPET = Path(__file__).with_name("cq_wait_backoff_snippet.cpp")


def load_helper() -> str:
    if not SNIPPET.is_file():
        raise SystemExit(f"missing {SNIPPET}")
    return "\n" + SNIPPET.read_text().strip() + "\n\n"


def strip_old_helper(text: str) -> str:
    start = text.find("// Optional host backoff")
    if start == -1:
        start = text.find("inline long cq_wait_sleep_us")
    if start == -1:
        start = text.find("inline void cq_wait_backoff")
    if start == -1:
        return text
    for marker in (
        "\n// The timeout counts",
        "\n// Cancellable timeout",
        "\ntemplate <typename StillWaiting",
        "\nclass MockCqBacking",
    ):
        end = text.find(marker, start)
        if end != -1:
            return text[:start] + text[end:]
    return text


def insert_helper_after_irq_ctx(text: str) -> str:
    m = re.search(r"(struct CqIrqWaitContext \{[^}]+\};\n)", text, flags=re.DOTALL)
    if m:
        return text[: m.end()] + load_helper() + text[m.end() :]
    anchor = re.search(r"\nnamespace \{\n", text)
    if not anchor:
        raise SystemExit("namespace anchor not found")
    return text[: anchor.end()] + load_helper() + text[anchor.end() :]


def patch_loops(text: str, path: Path) -> str:
    if "cq_backing.cpp" in path.name:
        if "cq_wait_backoff(/*yield_when_unset=*/true)" not in text:
            text = text.replace(
                "            std::this_thread::yield();\n        }\n    } else {",
                "            cq_wait_backoff(/*yield_when_unset=*/true);\n        }\n    } else {",
                1,
            )
        if "cq_wait_backoff(/*yield_when_unset=*/false)" not in text:
            text, n = re.subn(
                r"(// Untimed path was a pure busy-wait\. Sleep only when requested via env\.\n\s*)"
                r"cq_wait_backoff\(/\*yield_when_unset=\*/false\);",
                r"\1cq_wait_backoff(/*yield_when_unset=*/false);",
                text,
                count=1,
            )
            if "cq_wait_backoff(/*yield_when_unset=*/false)" not in text:
                text, n = re.subn(
                    r"(        while \(exit_condition == nullptr \|\| !exit_condition->load\(std::memory_order_acquire\)\) \{[^}]*"
                    r"if \(!still_waiting\(\)\) \{\s*break;\s*\}\s*)(\n        \})",
                    r"\1\n            cq_wait_backoff(/*yield_when_unset=*/false);\2",
                    text,
                    count=1,
                    flags=re.DOTALL,
                )
                if n != 1 and "cq_wait_backoff(/*yield_when_unset=*/false)" not in text:
                    raise SystemExit("cq_backing untimed wait loop patch failed")
    elif "system_memory_manager.cpp" in path.name:
        if "cq_wait_backoff(/*yield_when_unset=*/true)" not in text:
            text = text.replace(
                "            // Sleep briefly to avoid busy-waiting\n            std::this_thread::yield();",
                "            cq_wait_backoff(/*yield_when_unset=*/true);",
                1,
            )
        if "cq_wait_backoff(/*yield_when_unset=*/false)" not in text:
            text, n = re.subn(
                r"(    \} else \{\n        do \{.*?func_body\(\);\n)"
                r"(        \} while \(wait_condition\(\)\);\n    \})",
                r"\1            cq_wait_backoff(/*yield_when_unset=*/false);\n\2",
                text,
                count=1,
                flags=re.DOTALL,
            )
            if n != 1:
                raise SystemExit("system_memory_manager untimed wait loop patch failed")
    else:
        raise SystemExit(f"unsupported dispatch file: {path}")
    return text


def main() -> None:
    path = Path(sys.argv[1])
    text = path.read_text()
    if "cq_wait_spin_budget" in text:
        print("already on spin-then-sleep:", path)
        return

    if "cq_wait_backoff" in text or "TT_METAL_CQ_WAIT_SLEEP_US" in text:
        text = strip_old_helper(text)
        text = insert_helper_after_irq_ctx(text)
        text = patch_loops(text, path)
        path.write_text(text)
        print("upgraded:", path)
        return

    text = insert_helper_after_irq_ctx(text)
    text = patch_loops(text, path)
    path.write_text(text)
    print("patched:", path)


if __name__ == "__main__":
    main()