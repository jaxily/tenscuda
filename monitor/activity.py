"""Best-effort TensCUDA workload activity log (JSONL). Safe to call without the GUI."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

ACTIVITY_DIR = os.path.join(os.path.expanduser("~"), ".cache", "tenscuda")
ACTIVITY_PATH = os.path.join(ACTIVITY_DIR, "activity.jsonl")
_MAX_BYTES = 512 * 1024
_HEX_REV = re.compile(r"^[0-9a-f]{7,40}$", re.I)
_HF_CACHE = re.compile(r"models--([^/]+)")


def short_model_name(model: Any) -> str | None:
    """Friendly model label; never a HF ``snapshots/<hash>`` folder name."""
    if model is None:
        return None
    s = str(model).rstrip("/")
    if not s:
        return None
    # ~/.cache/huggingface/hub/models--Org--Name/snapshots/<rev>
    m = _HF_CACHE.search(s)
    if m:
        return m.group(1).split("--")[-1]
    last = s.rsplit("/", 1)[-1]
    if _HEX_REV.fullmatch(last):
        return None
    return last


def emit(phase: str, **fields: Any) -> None:
    """Append one activity event. Never raises into the caller."""
    try:
        os.makedirs(ACTIVITY_DIR, exist_ok=True)
        if "model" in fields:
            nice = short_model_name(fields.get("model"))
            if nice:
                fields = {**fields, "model": nice}
            else:
                fields = {k: v for k, v in fields.items() if k != "model"}
        row = {"ts": time.time(), "phase": phase, **{k: v for k, v in fields.items() if v is not None}}
        with open(ACTIVITY_PATH, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        try:
            if os.path.getsize(ACTIVITY_PATH) > _MAX_BYTES:
                _trim()
        except OSError:
            pass
    except Exception:
        pass


def _trim() -> None:
    try:
        with open(ACTIVITY_PATH) as fh:
            lines = fh.readlines()
        keep = lines[-200:]
        with open(ACTIVITY_PATH, "w") as fh:
            fh.writelines(keep)
    except OSError:
        pass


def latest(max_age_s: float = 120.0) -> dict[str, Any] | None:
    """Return the newest activity row if it is recent; else None (treat as idle)."""
    try:
        with open(ACTIVITY_PATH) as fh:
            lines = fh.readlines()
    except OSError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = row.get("ts")
        if isinstance(ts, (int, float)) and (time.time() - ts) > max_age_s:
            return None
        return row
    return None


def format_workload(row: dict[str, Any] | None) -> str:
    if not row:
        return "Idle"
    kind = str(row.get("kind") or "")
    phase = str(row.get("phase") or "running")
    if kind == "gpt_oss" or phase.startswith("gpt-oss"):
        parts = ["gpt-oss serving"]
        conc = row.get("concurrency")
        if isinstance(conc, int) and conc > 0:
            parts.append(f"c={conc}")
        rate = row.get("rate")
        unit = str(row.get("rate_unit") or "")
        if isinstance(rate, (int, float)) and unit and float(rate) > 0.05:
            if unit == "req/min":
                parts.append(f"{float(rate):.1f} req/min")
            else:
                parts.append(f"{float(rate):.1f} {unit}")
        inflight = row.get("in_flight")
        if isinstance(inflight, int):
            parts.append(f"in flight: {inflight}")
        return "  ·  ".join(parts)
    parts = [phase.replace("_", " ").capitalize()]
    short = short_model_name(row.get("model"))
    if short:
        parts.append(short)
    if row.get("params"):
        parts.append(str(row["params"]))
    if row.get("kind") == "video" or row.get("progress") is not None:
        try:
            pct = float(row["progress"]) * 100.0
            parts.append(f"{pct:.0f}%")
        except (TypeError, ValueError, KeyError):
            pass
        step = row.get("step")
        total = row.get("total_steps")
        if step is not None and total is not None:
            parts.append(f"step {step}/{total}")
        elif step is not None:
            parts.append(f"step {step}")
        if row.get("mode"):
            parts.append(str(row["mode"]))
    if row.get("tok_s") is not None:
        parts.append(f"{row['tok_s']} tok/s")
    if row.get("load_gib") is not None:
        parts.append(f"{row['load_gib']} GiB loaded")
    return "  ·  ".join(parts)


# One shared workload snapshot per UI frame so latest_workload + latest_chart
# do not each re-probe MiniMax / gpt-oss.
_WORKLOAD_FRAME: dict[str, Any] = {"at": 0.0, "max_age_s": None, "row": None}
_WORKLOAD_FRAME_TTL_S = 0.75


def latest_workload(max_age_s: float = 120.0) -> dict[str, Any] | None:
    """Prefer MiniMax video, then gpt-oss serving, else TensCUDA activity JSONL."""
    now = time.time()
    if (
        _WORKLOAD_FRAME.get("max_age_s") == max_age_s
        and (now - float(_WORKLOAD_FRAME.get("at") or 0.0)) < _WORKLOAD_FRAME_TTL_S
    ):
        return _WORKLOAD_FRAME.get("row")  # type: ignore[return-value]

    try:
        from monitor.minimax import fetch_live as minimax_live

        live = minimax_live()
    except Exception:
        live = None
    if live:
        _WORKLOAD_FRAME.update({"at": now, "max_age_s": max_age_s, "row": live})
        return live
    try:
        from monitor.gpt_oss import fetch_live as gpt_oss_live

        gpt = gpt_oss_live()
    except Exception:
        gpt = None
    if gpt:
        _WORKLOAD_FRAME.update({"at": now, "max_age_s": max_age_s, "row": gpt})
        return gpt
    row = latest(max_age_s=max_age_s)
    _WORKLOAD_FRAME.update({"at": now, "max_age_s": max_age_s, "row": row})
    return row


def latest_tok_s(max_age_s: float = 15.0) -> float | None:
    """Rolling decode speed from the newest activity row, or None if idle/stale."""
    info = latest_decode(max_age_s=max_age_s)
    return info["tok_s"] if info else None


def latest_decode(max_age_s: float = 15.0) -> dict[str, Any] | None:
    """Active decode info: ``tok_s``, short ``model`` name. None if idle/stale."""
    row = latest(max_age_s=max_age_s)
    if not row:
        return None
    phase = str(row.get("phase") or "")
    if phase in ("idle", "loading"):
        return None
    if row.get("kind") == "video":
        return None
    tok_s = row.get("tok_s")
    if tok_s is None:
        return None
    try:
        rate = float(tok_s)
    except (TypeError, ValueError):
        return None
    return {
        "tok_s": rate,
        "model": short_model_name(row.get("model")),
        "params": row.get("params"),
    }


def latest_chart(max_age_s: float = 120.0) -> dict[str, Any] | None:
    """Chart payload for the top series: video %, gpt-oss rate, or LLM tok/s."""
    row = latest_workload(max_age_s=max_age_s)
    if not row:
        return None
    if row.get("kind") == "video" or (
        row.get("progress") is not None
        and row.get("tok_s") is None
        and row.get("kind") != "gpt_oss"
    ):
        try:
            progress = float(row.get("progress") or 0.0)
        except (TypeError, ValueError):
            progress = 0.0
        return {
            "mode": "video",
            "value": max(0.0, min(100.0, progress * 100.0)),
            "unit": "%",
            "title": "Gen progress",
            "model": short_model_name(row.get("model")),
            "step": row.get("step"),
            "total_steps": row.get("total_steps"),
            "video_mode": row.get("mode"),
            "phase": row.get("phase"),
        }
    phase = str(row.get("phase") or "")
    if phase in ("idle", "loading"):
        return None
    if row.get("kind") == "gpt_oss" or phase.startswith("gpt-oss"):
        rate = row.get("rate")
        if rate is None:
            rate = row.get("tok_s")
        if rate is None:
            rate = row.get("req_per_min")
        if rate is None:
            # Still show an active series at 0 so the UI isn't blank mid-tick.
            rate = 0.0
        try:
            value = float(rate)
        except (TypeError, ValueError):
            value = 0.0
        unit = str(row.get("rate_unit") or ("tok/s" if row.get("tok_s") is not None else "req/min"))
        title = "Decode speed" if unit == "tok/s" else "req/min"
        return {
            "mode": "decode",
            "value": max(0.0, value),
            "unit": unit,
            "title": title,
            "model": short_model_name(row.get("model")) or "gpt-oss",
            "params": row.get("params"),
            "in_flight": row.get("in_flight"),
        }
    tok_s = row.get("tok_s")
    if tok_s is None:
        return None
    try:
        rate = float(tok_s)
    except (TypeError, ValueError):
        return None
    return {
        "mode": "decode",
        "value": rate,
        "unit": "tok/s",
        "title": "Decode speed",
        "model": short_model_name(row.get("model")),
        "params": row.get("params"),
    }
