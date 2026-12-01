#!/usr/bin/env python3
"""Decode/throughput ladder against gpt-oss OpenAI serve on tens.

Unlike the stability ladder, this reports per-user and aggregate completion tok/s
so we can pick a concurrency sweet spot.

Example (on tens):
  python3 scripts/gpt_oss_throughput_ladder.py --levels 1,2,4,8,16,32 --max-tokens 128
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics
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
        return {"ok": True, "url": url, "model_ids": ids}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "url": url, "error": f"{type(e).__name__}: {e}"}


def one_completion(
    base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    idx: int,
    unique_prompt: bool = True,
) -> dict:
    url = base.rstrip("/") + "/chat/completions"
    # Bust prefix-cache across concurrent/ladder requests so tok/s is honest.
    content = f"[req-{idx}-{time.time_ns()}]\n{prompt}" if unique_prompt else prompt
    t0 = time.perf_counter()
    try:
        payload = _http_json(
            "POST",
            url,
            {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            },
            timeout=timeout,
        )
        elapsed = time.perf_counter() - t0
        choice = (payload.get("choices") or [{}])[0]
        usage = payload.get("usage") or {}
        completion = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        content = ((choice.get("message") or {}).get("content")) or ""
        tok_s = (completion / elapsed) if elapsed > 0 else 0.0
        return {
            "idx": idx,
            "ok": True,
            "elapsed_s": round(elapsed, 3),
            "completion_tokens": completion,
            "prompt_tokens": prompt_tokens,
            "finish_reason": choice.get("finish_reason"),
            "content_chars": len(content),
            "tok_s": round(tok_s, 2),
        }
    except Exception as e:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        return {
            "idx": idx,
            "ok": False,
            "elapsed_s": round(elapsed, 3),
            "error": f"{type(e).__name__}: {e}",
            "tok_s": 0.0,
        }


def summarize_level(concurrency: int, wall: float, results: list[dict], health_after: dict) -> dict:
    ok = [r for r in results if r.get("ok")]
    fail = concurrency - len(ok)
    completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in ok)
    per_user = [float(r["tok_s"]) for r in ok]
    aggregate = (completion_tokens / wall) if wall > 0 else 0.0
    return {
        "concurrency": concurrency,
        "wall_s": round(wall, 3),
        "ok": len(ok),
        "fail": fail,
        "completion_tokens_total": completion_tokens,
        "aggregate_tok_s": round(aggregate, 2),
        "per_user_tok_s_mean": round(statistics.mean(per_user), 2) if per_user else None,
        "per_user_tok_s_median": round(statistics.median(per_user), 2) if per_user else None,
        "per_user_tok_s_min": round(min(per_user), 2) if per_user else None,
        "engine_alive_after": bool(health_after.get("ok")),
        "health_after": health_after,
        "results": results,
    }


def run_level(
    base: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    prompt: str,
    timeout: float,
    unique_prompt: bool = True,
) -> dict:
    health_before = probe_models(base)
    t0 = time.perf_counter()
    results: list[dict] = []
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(
                one_completion,
                base,
                model,
                prompt,
                max_tokens,
                timeout,
                i,
                unique_prompt,
            )
            for i in range(concurrency)
        ]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r["idx"])
    health_after = probe_models(base)
    out = summarize_level(concurrency, wall, results, health_after)
    out["health_before"] = health_before
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-url",
        default=os.environ.get("EXTRACT_BASE_URL", "http://127.0.0.1:20000/v1"),
    )
    p.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "openai/gpt-oss-20b"))
    p.add_argument("--levels", default="1,2,4,8,16,32")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument(
        "--prompt",
        default=(
            "Write a detailed technical paragraph about continuous batching in LLM servers. "
            "Keep going until the token budget is used."
        ),
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup requests at c=1 before ladder (use 5+ for fused p150 profile)",
    )
    p.add_argument("--sleep-between", type=float, default=3.0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--unique-prompt",
        action="store_true",
        default=True,
        help="Append a unique nonce per request (default) to avoid prefix-cache inflation",
    )
    p.add_argument("--shared-prompt", action="store_false", dest="unique_prompt")
    p.add_argument("--abort-on-dead", action="store_true", default=True)
    p.add_argument("--no-abort-on-dead", action="store_false", dest="abort_on_dead")
    args = p.parse_args(argv)

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    repo = Path(__file__).resolve().parents[1]
    out = args.out or (repo / "results" / f"gpt_oss_throughput_ladder_{_utc()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "ts": _utc(),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "prompt_chars": len(args.prompt),
        "unique_prompt": bool(args.unique_prompt),
        "levels": levels,
        "initial_health": probe_models(args.base_url),
        "warmup": [],
        "runs": [],
        "best_aggregate": None,
        "best_per_user": None,
    }

    print(
        f"base={args.base_url} model={args.model} max_tokens={args.max_tokens} "
        f"levels={levels} unique_prompt={args.unique_prompt}"
    )
    if not summary["initial_health"].get("ok"):
        print("ABORT: /v1/models not healthy", file=sys.stderr)
        out.write_text(json.dumps(summary, indent=2) + "\n")
        return 2

    for i in range(max(0, args.warmup)):
        print(f"\n=== warmup {i + 1}/{args.warmup} ===")
        warm = run_level(
            args.base_url,
            args.model,
            1,
            args.max_tokens,
            args.prompt,
            args.timeout,
            args.unique_prompt,
        )
        summary["warmup"].append(warm)
        print(
            f"warmup ok={warm['ok']} aggregate_tok_s={warm['aggregate_tok_s']} "
            f"per_user={warm['per_user_tok_s_mean']}"
        )
        if args.sleep_between > 0:
            time.sleep(args.sleep_between)

    best_agg = None
    best_user = None
    for c in levels:
        print(f"\n=== level concurrency={c} ===")
        run = run_level(
            args.base_url,
            args.model,
            c,
            args.max_tokens,
            args.prompt,
            args.timeout,
            args.unique_prompt,
        )
        summary["runs"].append(run)
        print(
            f"ok={run['ok']}/{c} wall_s={run['wall_s']} "
            f"aggregate_tok_s={run['aggregate_tok_s']} "
            f"per_user_mean={run['per_user_tok_s_mean']} "
            f"per_user_median={run['per_user_tok_s_median']} "
            f"alive={run['engine_alive_after']}"
        )
        if run["ok"] == c and run["engine_alive_after"]:
            cand_agg = (run["aggregate_tok_s"], c)
            cand_user = (run["per_user_tok_s_mean"] or 0.0, c)
            if best_agg is None or cand_agg[0] > best_agg[0]:
                best_agg = cand_agg
            if best_user is None or cand_user[0] > best_user[0]:
                best_user = cand_user
        elif args.abort_on_dead and not run["engine_alive_after"]:
            print("ABORT: engine dead after level")
            break
        if args.sleep_between > 0 and c != levels[-1]:
            time.sleep(args.sleep_between)

    summary["best_aggregate"] = (
        {"concurrency": best_agg[1], "aggregate_tok_s": best_agg[0]} if best_agg else None
    )
    summary["best_per_user"] = (
        {"concurrency": best_user[1], "per_user_tok_s_mean": best_user[0]} if best_user else None
    )
    summary["final_health"] = probe_models(args.base_url)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nbest_aggregate={summary['best_aggregate']}")
    print(f"best_per_user={summary['best_per_user']}")
    print(f"wrote {out}")
    return 0 if summary["final_health"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
