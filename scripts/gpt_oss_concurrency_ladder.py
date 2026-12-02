#!/usr/bin/env python3
"""Minimal concurrency ladder against gpt-oss OpenAI serve (ragmd EngineCore repro).

Runs parallel /v1/chat/completions at c=1,2,4 (configurable). Writes JSON summary.
Intended host: tens, default http://127.0.0.1:20000/v1

Example:
  python3 scripts/gpt_oss_concurrency_ladder.py
  python3 scripts/gpt_oss_concurrency_ladder.py --max-tokens 4096 --levels 1,2,4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")


def _http_json(method: str, url: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_models(base: str, timeout: float = 10.0) -> dict:
    url = base.rstrip("/") + "/models"
    try:
        payload = _http_json("GET", url, timeout=timeout)
        ids = [m.get("id") for m in payload.get("data") or []]
        return {"ok": True, "url": url, "model_ids": ids, "raw": payload}
    except Exception as e:  # noqa: BLE001 — ladder must record any failure
        return {"ok": False, "url": url, "error": f"{type(e).__name__}: {e}"}


def one_completion(
    base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    idx: int,
) -> dict:
    url = base.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()
    try:
        payload = _http_json(
            "POST",
            url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            },
            timeout=timeout,
        )
        elapsed = time.perf_counter() - t0
        choice = (payload.get("choices") or [{}])[0]
        usage = payload.get("usage") or {}
        content = ((choice.get("message") or {}).get("content")) or ""
        return {
            "idx": idx,
            "ok": True,
            "elapsed_s": round(elapsed, 3),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "content_chars": len(content),
        }
    except Exception as e:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        return {
            "idx": idx,
            "ok": False,
            "elapsed_s": round(elapsed, 3),
            "error": f"{type(e).__name__}: {e}",
        }


def run_level(
    base: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    prompt: str,
    timeout: float,
) -> dict:
    health_before = probe_models(base)
    t0 = time.perf_counter()
    results: list[dict] = []
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(one_completion, base, model, prompt, max_tokens, timeout, i)
            for i in range(concurrency)
        ]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r["idx"])
    ok_n = sum(1 for r in results if r.get("ok"))
    health_after = probe_models(base)
    return {
        "concurrency": concurrency,
        "wall_s": round(wall, 3),
        "ok": ok_n,
        "fail": concurrency - ok_n,
        "health_before": {"ok": health_before.get("ok"), "error": health_before.get("error")},
        "health_after": {"ok": health_after.get("ok"), "error": health_after.get("error")},
        "engine_alive_after": bool(health_after.get("ok")),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-url",
        default=os.environ.get("EXTRACT_BASE_URL", "http://127.0.0.1:20000/v1"),
    )
    p.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "openai/gpt-oss-20b"))
    p.add_argument("--levels", default="1,2,4", help="Comma-separated concurrency levels")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument(
        "--prompt",
        default="Reply with exactly: OK",
        help="User message content",
    )
    p.add_argument(
        "--graphrag-prompt",
        action="store_true",
        help="Use a longer extract-shaped prompt instead of the short default",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default results/gpt_oss_concurrency_ladder_<ts>.json)",
    )
    p.add_argument(
        "--sleep-between",
        type=float,
        default=2.0,
        help="Seconds to sleep between levels (let engine settle)",
    )
    p.add_argument(
        "--abort-on-dead",
        action="store_true",
        default=True,
        help="Stop ladder if /v1/models dies after a level (default on)",
    )
    p.add_argument("--no-abort-on-dead", action="store_false", dest="abort_on_dead")
    p.add_argument(
        "--soak-waves",
        type=int,
        default=0,
        help="After ladder, repeat the last level this many times (soak)",
    )
    p.add_argument(
        "--long-prompt",
        action="store_true",
        help="Use a ~14k-char repeated clinical prompt (stresses prefill)",
    )
    args = p.parse_args(argv)

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    prompt = args.prompt
    if args.graphrag_prompt:
        prompt = (
            "Extract medical entities as JSON array of objects with keys "
            "name, type, evidence. Text: Patient received metformin 500mg BID "
            "for type 2 diabetes. Also list any adverse events. Be concise."
        )
    if args.long_prompt:
        prompt = (
            "Extract all drugs, doses, conditions, labs, and adverse events as JSON.\n\n"
            + ("Section. Patient on metformin 500mg BID, lisinopril 10mg daily, A1c 8.2. " * 200)
        )

    repo = Path(__file__).resolve().parents[1]
    out = args.out
    if out is None:
        out = repo / "results" / f"gpt_oss_concurrency_ladder_{_utc()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "ts": _utc(),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "prompt_chars": len(prompt),
        "graphrag_prompt": bool(args.graphrag_prompt),
        "levels": levels,
        "initial_health": probe_models(args.base_url),
        "runs": [],
        "max_stable_concurrency": None,
        "first_dead_at": None,
    }

    print(f"base={args.base_url} model={args.model} max_tokens={args.max_tokens}")
    print(f"initial health ok={summary['initial_health'].get('ok')} ids={summary['initial_health'].get('model_ids')}")
    if not summary["initial_health"].get("ok"):
        print("ABORT: /v1/models not healthy", file=sys.stderr)
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {out}")
        return 2

    max_stable = 0
    for c in levels:
        print(f"\n=== level concurrency={c} ===")
        run = run_level(args.base_url, args.model, c, args.max_tokens, prompt, args.timeout)
        summary["runs"].append(run)
        alive = run["engine_alive_after"]
        print(
            f"ok={run['ok']}/{c} wall_s={run['wall_s']} "
            f"engine_alive_after={alive} health_after={run['health_after']}"
        )
        for r in run["results"]:
            if r.get("ok"):
                print(
                    f"  [{r['idx']}] ok tokens={r.get('completion_tokens')} "
                    f"elapsed_s={r['elapsed_s']}"
                )
            else:
                print(f"  [{r['idx']}] FAIL {r.get('error')}")

        if run["ok"] == c and alive:
            max_stable = c
        else:
            if summary["first_dead_at"] is None:
                summary["first_dead_at"] = {
                    "concurrency": c,
                    "ok": run["ok"],
                    "engine_alive_after": alive,
                }
            if args.abort_on_dead and not alive:
                print("ABORT: engine dead after level; stopping ladder")
                break
        if args.sleep_between > 0 and c != levels[-1]:
            time.sleep(args.sleep_between)

    summary["max_stable_concurrency"] = max_stable if max_stable > 0 else None

    if args.soak_waves > 0 and levels and max_stable == levels[-1]:
        c = levels[-1]
        summary["soak"] = []
        print(f"\n=== soak {args.soak_waves} waves at c={c} ===")
        for wave in range(1, args.soak_waves + 1):
            run = run_level(args.base_url, args.model, c, args.max_tokens, prompt, args.timeout)
            run["wave"] = wave
            summary["soak"].append(run)
            print(
                f"wave {wave}: ok={run['ok']}/{c} wall_s={run['wall_s']} "
                f"alive={run['engine_alive_after']}"
            )
            if not run["engine_alive_after"]:
                if summary["first_dead_at"] is None:
                    summary["first_dead_at"] = {"soak_wave": wave, "concurrency": c}
                break
            if args.sleep_between > 0 and wave != args.soak_waves:
                time.sleep(args.sleep_between)

    # final health
    summary["final_health"] = probe_models(args.base_url)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nmax_stable_concurrency={summary['max_stable_concurrency']}")
    print(f"wrote {out}")
    return 0 if summary["final_health"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
