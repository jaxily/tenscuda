"""Best-effort MiniMax-H3 / tt-model video job probe for the card monitor."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE = "http://127.0.0.1:20000"
_ACTIVE = frozenset({"running", "queued", "pending", "processing", "in_progress"})
_NEG_TTL_S = 60.0
_FRAME_TTL_S = 0.75  # share one result across latest_workload + latest_chart
_EXPECT_TTL_S = 60.0

_NEG: dict[str, Any] = {"until": 0.0, "reason": None}
_FRAME: dict[str, Any] = {"at": 0.0, "row": None}
_EXPECT: dict[str, Any] = {"at": 0.0, "ok": None}
_STATE: str | None = None  # last logged availability state


def base_url() -> str:
    return (os.environ.get("MINIMAX_URL") or DEFAULT_BASE).rstrip("/")


def _log_state(state: str, detail: str = "") -> None:
    """Log once per state change (not per poll)."""
    global _STATE
    if state == _STATE:
        return
    _STATE = state
    msg = f"minimax: {state}"
    if detail:
        msg = f"{msg} ({detail})"
    print(msg, file=sys.stderr, flush=True)


def _get_json(path: str, timeout: float = 0.4) -> tuple[str, Any | None]:
    """Return (status, payload). status is ok|404|error."""
    try:
        req = urllib.request.Request(f"{base_url()}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return "ok", json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "404", None
        return "error", None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
        return "error", None


def short_model(name: Any) -> str | None:
    if not name:
        return None
    s = str(name).rstrip("/")
    if not s:
        return None
    return s.rsplit("/", 1)[-1]


def _looks_like_minimax_model(text: str) -> bool:
    low = text.lower()
    return ("minimax" in low) or ("video" in low and "gpt-oss" not in low)


def _models_include_minimax(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    rows = payload.get("data")
    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in ("id", "root", "model", "owned_by"):
            val = row.get(key)
            if val is not None and _looks_like_minimax_model(str(val)):
                return True
    return False


def _minimax_expected(*, force: bool = False) -> bool:
    """True when MINIMAX_URL is set or :20000 advertises a MiniMax/video model."""
    if os.environ.get("MINIMAX_URL"):
        return True
    now = time.time()
    if (
        not force
        and _EXPECT.get("ok") is not None
        and (now - float(_EXPECT.get("at") or 0.0)) < _EXPECT_TTL_S
    ):
        return bool(_EXPECT["ok"])
    status, payload = _get_json("/v1/models", timeout=0.35)
    ok = status == "ok" and _models_include_minimax(payload)
    _EXPECT.update({"at": now, "ok": ok})
    return ok


def _mark_unavailable(reason: str) -> None:
    _NEG["until"] = time.time() + _NEG_TTL_S
    _NEG["reason"] = reason
    _log_state("unavailable", f"{reason}, backing off {_NEG_TTL_S:.0f}s")


def _unavailable() -> bool:
    return time.time() < float(_NEG.get("until") or 0.0)


def fetch_live() -> dict[str, Any] | None:
    """Return a monitor activity row for the newest active video job, or None.

    Negative-caches 404/connection/timeout for 60s. Skips probing unless
    MiniMax is expected. Caches the result briefly so one frame's
    ``latest_workload`` + ``latest_chart`` share a single HTTP probe.
    """
    now = time.time()
    if (now - float(_FRAME.get("at") or 0.0)) < _FRAME_TTL_S:
        return _FRAME.get("row")  # type: ignore[return-value]

    if _unavailable():
        _FRAME.update({"at": now, "row": None})
        return None

    if not _minimax_expected():
        _log_state("skipped", "no MINIMAX_URL / no MiniMax video model")
        _FRAME.update({"at": now, "row": None})
        return None

    status, payload = _get_json("/v1/videos/generations")
    if status in ("404", "error"):
        _mark_unavailable(status)
        _FRAME.update({"at": now, "row": None})
        return None

    if not isinstance(payload, dict):
        _FRAME.update({"at": now, "row": None})
        return None

    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        _log_state("available", "idle")
        _FRAME.update({"at": now, "row": None})
        return None

    active: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        status_s = str(row.get("status") or "").lower()
        if status_s in _ACTIVE:
            active.append(row)
    if not active:
        _log_state("available", "idle")
        _FRAME.update({"at": now, "row": None})
        return None

    # Prefer actively running over queued; then most recently started/created.
    def _rank(row: dict[str, Any]) -> tuple:
        st = str(row.get("status") or "").lower()
        running = 0 if st == "running" else 1
        started = row.get("started_at") or row.get("created_at") or 0
        try:
            started_f = float(started)
        except (TypeError, ValueError):
            started_f = 0.0
        return (running, -started_f)

    job = sorted(active, key=_rank)[0]
    req = job.get("request") if isinstance(job.get("request"), dict) else {}
    h_status, health = _get_json("/v1/health")
    model = None
    if h_status == "ok" and isinstance(health, dict):
        model = short_model(health.get("model"))
    if not model:
        model = "MiniMax-H3"

    progress = job.get("progress")
    try:
        progress_f = float(progress) if progress is not None else None
    except (TypeError, ValueError):
        progress_f = None

    phase = str(job.get("phase") or job.get("status") or "generating")
    result = {
        "ts": job.get("started_at") or job.get("created_at"),
        "phase": phase,
        "kind": "video",
        "model": model,
        "progress": progress_f,
        "step": job.get("step"),
        "total_steps": job.get("total_steps"),
        "mode": req.get("mode") or job.get("mode"),
        "status": job.get("status"),
        "job_id": job.get("id"),
        "elapsed_s": job.get("elapsed_s"),
    }
    _log_state("available", str(job.get("status") or "running"))
    # Clear any prior negative cache on success.
    _NEG["until"] = 0.0
    _NEG["reason"] = None
    _FRAME.update({"at": now, "row": result})
    return result


def reset_cache() -> None:
    """Test helper."""
    global _STATE
    _NEG.update({"until": 0.0, "reason": None})
    _FRAME.update({"at": 0.0, "row": None})
    _EXPECT.update({"at": 0.0, "ok": None})
    _STATE = None
