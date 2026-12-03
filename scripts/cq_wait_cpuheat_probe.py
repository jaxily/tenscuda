#!/usr/bin/env python3
"""Light-load vLLM EngineCore CPU + single-stream tok/s (same protocol as cpuheat_2026-12-02)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_proc_ticks(pid: int) -> int:
    parts = open(f"/proc/{pid}/stat").read().split()
    return int(parts[13]) + int(parts[14])


def tctl_c() -> float | None:
    for p in Path("/sys/class/hwmon").glob("hwmon*/temp1_input"):
        try:
            return int(p.read_text()) / 1000.0
        except OSError:
            continue
    return None


def engine_on_device(device: str) -> int | None:
    dev = f"/dev/tenstorrent/{device}"
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        comm = open(f"/proc/{pid}/comm", errors="replace").read().strip()
        if "EngineCore" not in comm and "EngineCor" not in comm:
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.readlink(f"/proc/{pid}/fd/{fd}") == dev:
                    return pid
        except (FileNotFoundError, OSError):
            continue
    return None


def cpu_pct(pid: int, seconds: float) -> float:
    hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    c0 = read_proc_ticks(pid)
    t0 = time.monotonic()
    time.sleep(seconds)
    c1 = read_proc_ticks(pid)
    dt = time.monotonic() - t0
    return 100.0 * ((c1 - c0) / hz) / dt


def chat(base: str, model: str, max_tokens: int, prompt: str) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    lat = time.perf_counter() - t0
    out = data["usage"]["completion_tokens"]
    return {"latency_s": lat, "out_tok": out, "tok_s": out / lat if lat > 0 else 0.0}


light_load_stop = [False]


def light_load_worker(base: str, model: str) -> None:
    prompt = "Count from 1 to 3, one number per line."
    while not light_load_stop[0]:
        try:
            chat(base, model, 16, prompt)
        except (urllib.error.URLError, TimeoutError, KeyError):
            time.sleep(0.2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--model", default=os.environ.get("HF_MODEL", "llama-test"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline-json", type=Path, default=None)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}/v1"
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=5)
    except urllib.error.URLError as e:
        print(f"serve not healthy on :{args.port}: {e}", file=sys.stderr)
        return 1

    pid = engine_on_device(args.device)
    if pid is None:
        print("no VLLM::EngineCore on device", args.device, file=sys.stderr)
        return 1

    summary: dict = {
        "label": args.label,
        "engine_pid": pid,
        "port": args.port,
        "model": args.model,
        "cq_wait_mode": os.environ.get("TT_METAL_CQ_WAIT_MODE"),
        "cq_wait_sleep_us": os.environ.get("TT_METAL_CQ_WAIT_SLEEP_US"),
    }

    summary["idle_cpu_pct"] = cpu_pct(pid, 5.0)
    summary["idle_Tctl"] = tctl_c()

    light_load_stop[0] = False
    th = threading.Thread(target=light_load_worker, args=(base, args.model), daemon=True)
    th.start()
    time.sleep(3.0)
    summary["light_cpu_pct"] = cpu_pct(pid, 10.0)
    summary["light_Tctl"] = tctl_c()
    light_load_stop[0] = True
    th.join(timeout=30)

    prompts = [
        (80, "Write exactly eighty tokens about quiet office cooling."),
        (128, "Write exactly one hundred twenty eight tokens about PCIe interrupts."),
        (17, "Say hi in seventeen tokens or fewer."),
    ]
    bench: list[dict] = []
    cpu_samples: list[list[float]] = []
    sampler_stop = threading.Event()

    def sampler() -> None:
        while not sampler_stop.is_set():
            try:
                cpu_samples.append([time.time(), cpu_pct(pid, 2.0), tctl_c() or 0.0])
            except OSError:
                break

    st = threading.Thread(target=sampler, daemon=True)
    st.start()
    for max_tok, prompt in prompts * 3:  # 9 runs → take last 8 like prior bench
        try:
            bench.append(chat(base, args.model, max_tok, prompt))
        except Exception as ex:  # noqa: BLE001
            bench.append({"error": str(ex)})
    sampler_stop.set()
    st.join(timeout=10)
    bench = [r for r in bench if "error" not in r][:8]

    toks = [r["tok_s"] for r in bench]
    lats = [r["latency_s"] for r in bench]
    summary["n"] = len(bench)
    summary["bench_tok_s_mean"] = statistics.mean(toks) if toks else None
    summary["bench_tok_s_p50"] = statistics.median(toks) if toks else None
    summary["bench_lat_s_mean"] = statistics.mean(lats) if lats else None
    summary["bench_lat_s_p50"] = statistics.median(lats) if lats else None
    if cpu_samples:
        cpus = [s[1] for s in cpu_samples]
        tcts = [s[2] for s in cpu_samples if s[2]]
        summary["during_cpu_mean"] = statistics.mean(cpus)
        if tcts:
            summary["during_Tctl_mean"] = statistics.mean(tcts)
            summary["during_Tctl_max"] = max(tcts)

    payload = {"summary": summary, "results": bench, "cpu_samples": cpu_samples}

    if args.baseline_json and args.baseline_json.is_file():
        bl = json.loads(args.baseline_json.read_text())
        bs = bl.get("summary", bl)
        if summary.get("bench_tok_s_mean") and bs.get("bench_tok_s_mean"):
            payload["compare"] = {
                "baseline": {
                    "tok_s": bs["bench_tok_s_mean"],
                    "light_cpu": bs.get("light_cpu_pct"),
                    "during_cpu": bs.get("during_cpu_mean"),
                },
                "current": {
                    "tok_s": summary["bench_tok_s_mean"],
                    "light_cpu": summary.get("light_cpu_pct"),
                    "during_cpu": summary.get("during_cpu_mean"),
                },
            }
            if bs.get("bench_tok_s_mean"):
                payload["compare"]["tok_s_delta_pct"] = (
                    100.0
                    * (summary["bench_tok_s_mean"] - bs["bench_tok_s_mean"])
                    / bs["bench_tok_s_mean"]
                )
            if bs.get("light_cpu_pct") and summary.get("light_cpu_pct"):
                payload["compare"]["light_cpu_delta_pct"] = (
                    100.0
                    * (summary["light_cpu_pct"] - bs["light_cpu_pct"]) / bs["light_cpu_pct"]
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())