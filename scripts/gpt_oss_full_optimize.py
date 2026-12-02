#!/usr/bin/env python3
"""Full gpt-oss-20b serve optimization scrub on tens (profiles, env, vLLM flags, ladders).

Writes results/gpt_oss_opt_matrix_<ts>.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


BUNDLE = "jashansinghTT/gpt-oss-20b-blackhole-fast"
API = "http://127.0.0.1:20000/v1"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")


def _ensure_tt_path() -> None:
    home = Path.home()
    tt = home / ".local/bin"
    if tt.is_dir():
        os.environ["PATH"] = f"{tt}{os.pathsep}{os.environ.get('PATH', '')}"


def _http_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_api(seconds: int = 600) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _http_ok(API + "/models"):
            return True
        time.sleep(10)
    return False


def tt_stop() -> None:
    subprocess.run(
        ["tt", "model", "stop", BUNDLE],
        capture_output=True,
        text=True,
        check=False,
    )
    time.sleep(2)


def docker_line(profile: str, vllm_extra: list[str] | None = None, env_override: dict[str, str] | None = None) -> str:
    cmd = ["tt", "serve", BUNDLE, "--profile", profile, "--print"]
    if vllm_extra:
        cmd.append("--")
        cmd.extend(vllm_extra)
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    line = ""
    for raw in out.strip().splitlines():
        if raw.startswith("docker run "):
            line = raw
    if not line:
        raise RuntimeError(f"no docker run line in tt serve --print\n{out}")
    if env_override:
        for key, val in env_override.items():
            line = re.sub(rf"--env {re.escape(key)}=\S+\s*", "", line)
        inject = "".join(f" --env {k}={v}" for k, v in env_override.items())
        line = line.replace(" --publish ", f"{inject} --publish ", 1)
    return line


def run_docker(line: str) -> None:
    m = re.search(r"--name (\S+)", line)
    name = m.group(1) if m else ""
    if name:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    subprocess.Popen(
        line,
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def serve_tt(profile: str, vllm_extra: list[str] | None = None) -> None:
    tt_stop()
    cmd = ["tt", "serve", BUNDLE, "--profile", profile, "--device", "p150"]
    if vllm_extra:
        cmd.append("--")
        cmd.extend(vllm_extra)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_api():
        raise RuntimeError(f"API not up profile={profile}")


def serve_custom(
    profile: str,
    vllm_extra: list[str] | None = None,
    env_override: dict[str, str] | None = None,
) -> None:
    tt_stop()
    line = docker_line(profile, vllm_extra=vllm_extra, env_override=env_override)
    run_docker(line)
    if not wait_api(900):
        raise RuntimeError(f"API not up custom profile={profile} env={env_override}")


def run_ladder(
    repo: Path,
    out_suffix: str,
    levels: str,
    max_tokens: int,
    warmup: int,
    shared: bool,
) -> Path:
    out = repo / "results" / f"gpt_oss_opt_{out_suffix}_{_utc()}.json"
    cmd = [
        sys.executable,
        str(repo / "scripts/gpt_oss_throughput_ladder.py"),
        "--levels",
        levels,
        "--max-tokens",
        str(max_tokens),
        "--warmup",
        str(warmup),
        "--out",
        str(out),
        "--sleep-between",
        "2",
    ]
    if shared:
        cmd.append("--shared-prompt")
    subprocess.run(cmd, check=True)
    return out


@dataclass
class Experiment:
    tag: str
    profile: str
    levels: str = "1,8,32"
    max_tokens: int = 128
    warmup: int = 2
    shared: bool = False
    vllm_extra: list[str] = field(default_factory=list)
    env_override: dict[str, str] | None = None
    use_tt_serve: bool = True


EXPERIMENTS: list[Experiment] = [
    Experiment("tp_std", "p150-throughput"),
    Experiment(
        "tp_batched_65k",
        "p150-throughput",
        vllm_extra=["--max-num-batched-tokens", "65536"],
    ),
    Experiment(
        "tp_batched_16k",
        "p150-throughput",
        vllm_extra=["--max-num-batched-tokens", "16384"],
    ),
    Experiment(
        "tp_maxseqs_24",
        "p150-throughput",
        vllm_extra=["--max-num-seqs", "24"],
        levels="1,8,24",
    ),
    Experiment(
        "hybrid_fused_env",
        "p150-throughput",
        env_override={
            "GPT_OSS_20B_FUSED_B1": "1",
            "GPT_OSS_20B_FUSED_B1_TP1": "1",
            "GPT_OSS_20B_TP1_ND_EXPERTS": "0",
            "TT_MODEL_PROFILE": "p150-throughput",
        },
        use_tt_serve=False,
    ),
    Experiment(
        "hybrid_fused_balanced_nd",
        "p150-throughput",
        env_override={
            "GPT_OSS_20B_FUSED_B1": "1",
            "GPT_OSS_20B_FUSED_B1_TP1": "1",
            "GPT_OSS_20B_TP1_ND_EXPERTS": "balanced",
            "TT_MODEL_PROFILE": "p150-throughput",
        },
        use_tt_serve=False,
    ),
    Experiment("fused_c1", "p150", levels="1,4", warmup=5),
    Experiment(
        "tp_cached_c32",
        "p150-throughput",
        levels="32",
        warmup=1,
        shared=True,
    ),
]


def main() -> int:
    _ensure_tt_path()
    repo = Path(__file__).resolve().parents[1]
    ts = _utc()
    matrix_out = repo / "results" / f"gpt_oss_opt_matrix_{ts}.json"
    summary: dict = {"ts": ts, "host": os.uname().nodename, "bundle": BUNDLE, "experiments": []}

    for exp in EXPERIMENTS:
        print(f"\n========== {exp.tag} ==========", flush=True)
        try:
            if exp.use_tt_serve and not exp.env_override:
                serve_tt(exp.profile, exp.vllm_extra or None)
            else:
                serve_custom(exp.profile, exp.vllm_extra or None, exp.env_override)
            ladder_json = run_ladder(
                repo,
                exp.tag,
                exp.levels,
                exp.max_tokens,
                exp.warmup,
                exp.shared,
            )
            data = json.loads(ladder_json.read_text())
            best = data.get("best_aggregate")
            entry = {
                "tag": exp.tag,
                "profile": exp.profile,
                "env_override": exp.env_override,
                "vllm_extra": exp.vllm_extra,
                "levels": exp.levels,
                "shared_prompt": exp.shared,
                "ladder_json": str(ladder_json.name),
                "best_aggregate": best,
                "best_per_user": data.get("best_per_user"),
                "runs": [
                    {
                        "c": r.get("concurrency"),
                        "aggregate_tok_s": r.get("aggregate_tok_s"),
                        "per_user_mean": r.get("per_user_tok_s_mean"),
                        "alive": r.get("engine_alive_after"),
                    }
                    for r in data.get("runs") or []
                ],
                "ok": True,
            }
        except Exception as e:  # noqa: BLE001
            entry = {"tag": exp.tag, "ok": False, "error": f"{type(e).__name__}: {e}"}
        summary["experiments"].append(entry)
        matrix_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(entry, indent=2), flush=True)

    # leave best-effort throughput serve
    try:
        serve_tt("p150-throughput")
    except Exception:  # noqa: BLE001
        pass

    print(f"\nWrote {matrix_out}")
    winners = sorted(
        [e for e in summary["experiments"] if e.get("ok") and e.get("best_aggregate")],
        key=lambda e: e["best_aggregate"]["aggregate_tok_s"],
        reverse=True,
    )
    if winners:
        print("Top aggregate:", winners[0]["tag"], winners[0]["best_aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())