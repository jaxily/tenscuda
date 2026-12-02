#!/usr/bin/env python3
"""Animate the Solar Topper hero still with MiniMax-H3 fl2va (loopable for the site)."""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("MINIMAX_URL", "http://127.0.0.1:20000")
NUM_FRAMES = int(os.environ.get("H3_NUM_FRAMES", "124"))
STEPS = int(os.environ.get("H3_STEPS", "8"))
SEED = int(os.environ.get("H3_SEED", "2604"))

PROMPT = (
    "Premium Solar Topper website hero video, locked 1:1 branded ad composition. "
    "Keep the exact same luxury white home with blue solar panels, palm trees, sunset sky, "
    "crystal pool, SOLAR TOPPER logo top-right, and bold headline "
    "WHAT'S DRIVING YOUR BILL? at the bottom — text and logo stay sharp, readable, and unmoved. "
    "Subtle cinematic life only: gentle pool ripples reflecting golden sunset light, "
    "soft palm frond sway, warm lens-flare shimmer from the sun on the left, "
    "interior house lights glow steadily, very slow push-in toward the home. "
    "Photoreal golden-hour luxury solar lifestyle, no new objects, no people, "
    "no morphing text, no warping logo. "
    "Audio: soft evening ambience — light breeze in palms, gentle pool water, distant birds, "
    "calm premium brand feel."
)


def api(method: str, path: str, body: dict | None = None, timeout: int = 180):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if "json" in (r.headers.get("Content-Type") or ""):
            return json.load(r)
        return r.read()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to Solar Topper still (JPEG/PNG)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(
            os.path.expanduser(
                f"~/videos/minimax_h3/solartopper_hero_seed{SEED}_f{NUM_FRAMES}_s{STEPS}.mp4"
            )
        ),
    )
    p.add_argument("--frames", type=int, default=NUM_FRAMES)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    img = args.image.expanduser().resolve()
    if not img.is_file():
        print(f"missing image: {img}", file=sys.stderr)
        return 2

    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"
    data_url = f"data:{mime};base64,{b64}"

    body = {
        "prompt": PROMPT,
        "mode": "fl2va",
        "aspect_ratio": "1:1",
        "num_frames": args.frames,
        "steps": args.steps,
        "seed": args.seed,
        # Same first+last → loopable hero for solartopper.com
        "image_prompts": [
            {"image": data_url, "position": "first"},
            {"image": data_url, "position": "last"},
        ],
    }

    health = api("GET", "/v1/health", timeout=30)
    print(
        f"ready: {health.get('model')} {health.get('profile')} | "
        f"frames={args.frames} steps={args.steps} seed={args.seed}",
        flush=True,
    )

    try:
        resp = api("POST", "/v1/videos/generations", body, timeout=120)
    except urllib.error.HTTPError as e:
        print(e.read().decode("utf-8", "replace"), file=sys.stderr)
        return 1

    vid = resp["id"]
    print(json.dumps({k: resp.get(k) for k in ("id", "status", "request")}, indent=2))
    print(f"queued {vid}", flush=True)

    for i in range(360):
        st = api("GET", f"/v1/videos/generations/{vid}", timeout=30)
        status = st.get("status")
        print(
            f"t={i + 1} status={status} progress={st.get('progress')} step={st.get('step')}",
            flush=True,
        )
        if status == "completed":
            print("timings", json.dumps(st.get("timings"), indent=2))
            print("result", json.dumps(st.get("result"), indent=2))
            raw = api("GET", f"/v1/videos/generations/{vid}/download", timeout=180)
            assert isinstance(raw, (bytes, bytearray))
            out = args.out.expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(raw)
            meta = {
                "id": vid,
                "elapsed_s": st.get("elapsed_s"),
                "timings": st.get("timings"),
                "result": st.get("result"),
                "path": str(out),
                "seed": args.seed,
                "num_frames": args.frames,
                "steps": args.steps,
                "prompt": PROMPT,
                "source_image": str(img),
            }
            out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            print(f"wrote {out} ({len(raw)} bytes)", flush=True)
            return 0
        if status in ("failed", "error", "cancelled"):
            print(json.dumps(st, indent=2))
            return 1
        time.sleep(5)

    print("TIMEOUT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
