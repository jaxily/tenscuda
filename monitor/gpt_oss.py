"""Best-effort gpt-oss / vLLM activity probe for the TensCUDA monitor.

Polls :20000/metrics + cheap docker/pgrep signals on a 3–5s cache so the
1s UI refresh never blocks on subprocess/network.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE = "http://127.0.0.1:20000"
DEFAULT_CONTAINER = "tt-model-gpt-oss-20b-blackhole-fast-p150"
_CACHE_TTL_S = 4.0
_CHAT_RECENT_S = 30.0

_CACHE: dict[str, Any] = {"at": 0.0, "row": None}
_METRICS_PREV: dict[str, Any] = {
    "at": 0.0,
    "gen_tokens": None,
    "chat_requests": None,
}

_GEN_TOKENS_RE = re.compile(
    r"^(?:vllm:)?(?:generation_tokens_total|counter_generation_tokens_total)"
    r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
    re.M,
)
_REQ_RUNNING_RE = re.compile(
    r"^(?:vllm:)?(?:num_requests_running|gauge_scheduler_running)"
    r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
    re.M,
)
_REQ_WAITING_RE = re.compile(
    r"^(?:vllm:)?(?:num_requests_waiting|gauge_scheduler_waiting)"
    r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
    re.M,
)
_CONCURRENCY_RE = re.compile(r"--concurrency(?:\s+|=)(\d+)")


def base_url() -> str:
    return (
        os.environ.get("GPT_OSS_URL")
        or os.environ.get("EXTRACT_BASE_URL")
        or os.environ.get("MINIMAX_URL")
        or DEFAULT_BASE
    ).rstrip("/").removesuffix("/v1")


def container_name() -> str:
    return os.environ.get("GPT_OSS_CONTAINER") or DEFAULT_CONTAINER


def _get_text(path: str, timeout: float = 0.35) -> str | None:
    try:
        req = urllib.request.Request(f"{base_url()}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _parse_prometheus_sum(text: str, pattern: re.Pattern[str]) -> float | None:
    total = 0.0
    found = False
    for m in pattern.finditer(text):
        try:
            total += float(m.group(1))
            found = True
        except ValueError:
            continue
    return total if found else None


def _parse_http_chat_total(text: str) -> float | None:
    total = 0.0
    found = False
    for line in text.splitlines():
        if "http_requests_total" not in line or "/v1/chat/completions" not in line:
            continue
        if 'method="POST"' not in line and "method=POST" not in line:
            continue
        if 'status="2xx"' not in line and 'status="200"' not in line and 'status="2' not in line:
            # Accept unlabeled status if handler+method match.
            if "status=" in line and "2xx" not in line and '"2' not in line:
                continue
        m = re.search(r"\s([0-9.eE+-]+)\s*$", line)
        if not m:
            continue
        try:
            total += float(m.group(1))
            found = True
        except ValueError:
            continue
    return total if found else None


def _parse_metrics(text: str) -> dict[str, float | None]:
    return {
        "gen_tokens": _parse_prometheus_sum(text, _GEN_TOKENS_RE),
        "running": _parse_prometheus_sum(text, _REQ_RUNNING_RE),
        "waiting": _parse_prometheus_sum(text, _REQ_WAITING_RE),
        "chat_requests": _parse_http_chat_total(text),
    }


def _docker_chat_count_since(seconds: float = _CHAT_RECENT_S) -> int | None:
    """Count POST /v1/chat/completions lines in recent docker logs. Never raises."""
    name = container_name()
    try:
        out = subprocess.run(
            [
                "docker",
                "logs",
                "--since",
                f"{max(1, int(seconds))}s",
                name,
            ],
            capture_output=True,
            text=True,
            timeout=1.2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    blob = (out.stdout or "") + "\n" + (out.stderr or "")
    return blob.count("POST /v1/chat/completions")


def _ragmd_graphrag_concurrency() -> int | None:
    """Return --concurrency from a live ragmd_graphrag process, or None."""
    try:
        out = subprocess.run(
            ["pgrep", "-af", "ragmd_graphrag"],
            capture_output=True,
            text=True,
            timeout=0.6,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = [
        ln
        for ln in (out.stdout or "").splitlines()
        if "ragmd_graphrag" in ln and "pgrep" not in ln
    ]
    if not lines:
        return None
    for ln in lines:
        m = _CONCURRENCY_RE.search(ln)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return 0  # process up, concurrency flag absent


def _rate_from_counter(
    key: str, value: float | None, now: float
) -> float | None:
    """Delta/sec (or per-minute for chat_requests via caller)."""
    if value is None:
        return None
    prev_at = float(_METRICS_PREV.get("at") or 0.0)
    prev_val = _METRICS_PREV.get(key)
    _METRICS_PREV[key] = value
    if prev_val is None or prev_at <= 0:
        return None
    dt = now - prev_at
    if dt < 0.5:
        return None
    try:
        return max(0.0, (float(value) - float(prev_val)) / dt)
    except (TypeError, ValueError):
        return None


def probe(*, force: bool = False) -> dict[str, Any] | None:
    """Cached gpt-oss activity row for the monitor, or None if idle."""
    now = time.time()
    if not force and (now - float(_CACHE.get("at") or 0.0)) < _CACHE_TTL_S:
        return _CACHE.get("row")  # type: ignore[return-value]

    metrics_text = _get_text("/metrics", timeout=0.35)
    parsed = _parse_metrics(metrics_text) if metrics_text else {
        "gen_tokens": None,
        "running": None,
        "waiting": None,
        "chat_requests": None,
    }

    gen_tps = _rate_from_counter("gen_tokens", parsed.get("gen_tokens"), now)
    chat_rps = _rate_from_counter("chat_requests", parsed.get("chat_requests"), now)
    _METRICS_PREV["at"] = now

    chat_recent = _docker_chat_count_since(_CHAT_RECENT_S)
    concurrency = _ragmd_graphrag_concurrency()
    graphrag_up = concurrency is not None
    serving = bool(
        (chat_recent is not None and chat_recent > 0)
        or graphrag_up
        or (parsed.get("running") is not None and float(parsed["running"] or 0) > 0)
        or (chat_rps is not None and chat_rps > 0.02)
    )
    if not serving:
        _CACHE.update({"at": now, "row": None})
        return None

    req_per_min_metrics = (chat_rps * 60.0) if chat_rps is not None else None
    req_per_min_docker = None
    if chat_recent is not None and chat_recent > 0:
        # Approximate from the 30s docker window.
        req_per_min_docker = chat_recent * (60.0 / _CHAT_RECENT_S)
    # Prefer a live metrics delta; if the counter is flat between polls,
    # fall back to the docker window so the UI doesn't flash 0 mid-tick.
    if req_per_min_metrics is not None and req_per_min_metrics > 0.05:
        req_per_min = req_per_min_metrics
    elif req_per_min_docker is not None:
        req_per_min = req_per_min_docker
    else:
        req_per_min = req_per_min_metrics

    running = parsed.get("running")
    waiting = parsed.get("waiting")
    in_flight = None
    if running is not None:
        try:
            in_flight = int(float(running))
        except (TypeError, ValueError):
            in_flight = None

    row: dict[str, Any] = {
        "ts": now,
        "phase": "gpt-oss serving",
        "kind": "gpt_oss",
        "model": "gpt-oss",
        "source": "metrics" if metrics_text else "docker/pgrep",
        "chat_recent_30s": chat_recent,
        "graphrag": graphrag_up,
        "concurrency": concurrency if graphrag_up else None,
        "in_flight": in_flight,
        "waiting": int(float(waiting)) if waiting is not None else None,
        "tok_s": gen_tps,
        "req_per_min": req_per_min,
        "rate_unit": "tok/s" if gen_tps is not None else "req/min",
        "rate": gen_tps if gen_tps is not None else req_per_min,
    }
    _CACHE.update({"at": now, "row": row})
    return row


def fetch_live() -> dict[str, Any] | None:
    """Alias used by activity.latest_workload."""
    return probe()


def reset_cache() -> None:
    """Test helper."""
    _CACHE["at"] = 0.0
    _CACHE["row"] = None
    _METRICS_PREV["at"] = 0.0
    _METRICS_PREV["gen_tokens"] = None
    _METRICS_PREV["chat_requests"] = None
