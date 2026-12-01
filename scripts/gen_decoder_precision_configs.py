#!/usr/bin/env python3
"""Generate Llama-8B decoder precision/fidelity JSON configs for metal demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PRESETS: dict[str, dict] = {
    # Default ModelOptimizations.performance is mostly this for Llama-8B;
    # kept here as an explicit file for A/B harnesses.
    "mlp_bfp4_lofi": {
        "precision_cfg": {
            "FF1_FF3": "BFP4",
            "FF2": "BFP8",
            "WQKV": "BFP8",
            "WO": "BFP8",
            "KV_CACHE": "BFP8",
        },
        "fidelity_cfg": {
            "LI_FF1_FF3": "LOFI",
            "SDPA_DECODE": "HIFI2_NA",
        },
    },
    # Milder than full aggressive: BFP4 MLPs + attention weights, keep HIFI attention math.
    "weights_bfp4_hifi_attn": {
        "precision_cfg": {
            "FF1_FF3": "BFP4",
            "FF2": "BFP4",
            "WQKV": "BFP4",
            "WO": "BFP4",
            "KV_CACHE": "BFP8",
        },
        "fidelity_cfg": {
            "LI_FF1_FF3": "LOFI",
            "LI_FF2": "LOFI",
            "LI_QKV_DECODE": "HIFI2",
            "LI_O_DECODE": "HIFI2",
            "SDPA_DECODE": "HIFI2_NA",
        },
    },
    # Same as measured ~1346 tok/s path.
    "aggressive_bfp4_lofi": {
        "precision_cfg": {
            "FF1_FF3": "BFP4",
            "FF2": "BFP4",
            "WQKV": "BFP4",
            "WO": "BFP4",
            "KV_CACHE": "BFP8",
        },
        "fidelity_cfg": {
            "LI_FF1_FF3": "LOFI",
            "LI_FF2": "LOFI",
            "LI_QKV_DECODE": "LOFI",
            "LI_O_DECODE": "LOFI",
            "SDPA_DECODE": "HIFI2_NA",
        },
    },
    # Push harder toward 1500: BFP4 KV too.
    "aggressive_bfp4_kv": {
        "precision_cfg": {
            "FF1_FF3": "BFP4",
            "FF2": "BFP4",
            "WQKV": "BFP4",
            "WO": "BFP4",
            "KV_CACHE": "BFP4",
        },
        "fidelity_cfg": {
            "LI_FF1_FF3": "LOFI",
            "LI_FF2": "LOFI",
            "LI_QKV_DECODE": "LOFI",
            "LI_O_DECODE": "LOFI",
            "SDPA_DECODE": "HIFI2_NA",
        },
    },
}


def make_config(layer: dict, n_layers: int = 32) -> dict:
    return {"decoders": {str(i): layer for i in range(n_layers)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "configs",
    )
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--preset", action="append", choices=sorted(PRESETS), help="Write only these presets")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = args.preset or sorted(PRESETS)
    for name in names:
        path = args.out_dir / f"{name}.json"
        path.write_text(json.dumps(make_config(PRESETS[name], args.layers), indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
