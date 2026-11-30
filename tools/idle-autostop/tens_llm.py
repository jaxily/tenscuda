#!/usr/bin/env python3
"""CLI and idle watcher for an existing vLLM (or compatible) Docker container.

Commands:
  status      Show running state, last request, idle time, card clock/power
  ensure-up   docker start the existing container only; wait until /v1/models is 200
  stop        Graceful docker stop with a long timeout (use --dry-run to preview)
  watch       One-shot idle check used by the systemd user timer

Hard rules (enforced here):
  - Never recreate the container (no docker run / create / compose)
  - Never change the container restart policy
  - Never touch firmware or kernel drivers
  - watch will not stop anything unless config enabled=true and not --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config"
POST_RE = re.compile(
    r"^(?P<ts>20\d{2}-\d{2}-\d{2}T[0-9:.]+)Z\b.*"
    r"POST /v1/chat/completions",
    re.IGNORECASE,
)


def now_utc() -> datetime:
    return datetime.now(UTC)


def now_pt() -> datetime:
    return datetime.now(PT)


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def fmt_pt(dt: datetime | None) -> str:
    if dt is None:
        return "unknown"
    return dt.astimezone(PT).strftime("%Y-%m-%d %I:%M:%S %p PT")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # docker log timestamps can have >6 digit fractions
    if "." in text:
        head, rest = text.split(".", 1)
        frac = ""
        tz = ""
        for i, ch in enumerate(rest):
            if ch.isdigit():
                frac += ch
            else:
                tz = rest[i:]
                break
        frac = (frac + "000000")[:6]
        text = f"{head}.{frac}{tz or '+00:00'}"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "enabled": False,
        "idle_minutes": 60,
        "check_interval_minutes": 5,
        "container": "",
        "host": "127.0.0.1",
        "port": 20000,
        "ensure_up_timeout_sec": 900,
        "stop_timeout_sec": 180,
        "chat_smoke": True,
        "chat_model": "",
        "log_file": str(ROOT / "logs" / "idle-watcher.log"),
        "state_file": str(ROOT / "state.json"),
        "planned_stop_file": str(ROOT / "planned-stop"),
        "sysfs_telemetry": "",
        "busy_process_patterns": "",
        "busy_cmdline_regex": "",
    }
    if not path.exists():
        return cfg
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key not in {
            "enabled",
            "idle_minutes",
            "check_interval_minutes",
            "container",
            "host",
            "port",
            "ensure_up_timeout_sec",
            "stop_timeout_sec",
            "chat_smoke",
            "chat_model",
            "log_file",
            "state_file",
            "planned_stop_file",
            "sysfs_telemetry",
            "busy_process_patterns",
            "busy_cmdline_regex",
        }:
            continue
        if key in {
            "idle_minutes",
            "check_interval_minutes",
            "port",
            "ensure_up_timeout_sec",
            "stop_timeout_sec",
        }:
            cfg[key] = int(value)
        elif key in {"enabled", "chat_smoke"}:
            cfg[key] = value.lower() in {"1", "true", "yes", "on"}
        else:
            cfg[key] = value
    for key in ("log_file", "state_file", "planned_stop_file", "sysfs_telemetry"):
        raw = str(cfg.get(key) or "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        cfg[key] = str(path)
    return cfg


def log_line(cfg: dict[str, Any], message: str) -> None:
    path = Path(cfg["log_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{iso(now_utc())} {message}"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_state(cfg: dict[str, Any]) -> dict[str, Any]:
    path = Path(cfg["state_file"])
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(cfg: dict[str, Any], state: dict[str, Any]) -> None:
    path = Path(cfg["state_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def inspect_container(name: str) -> dict[str, Any] | None:
    proc = run(
        [
            "docker",
            "inspect",
            "--format",
            "{{json .}}",
            name,
        ],
        timeout=20,
    )
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def container_status(info: dict[str, Any] | None) -> dict[str, Any]:
    if not info:
        return {
            "exists": False,
            "running": False,
            "status": "missing",
            "started_at": None,
            "restart_policy": None,
            "health": None,
        }
    state = info.get("State") or {}
    policy = (info.get("HostConfig") or {}).get("RestartPolicy") or {}
    started = parse_iso(state.get("StartedAt"))
    # Docker uses year 1 / 0001 when never started/stopped
    if started and started.year < 2000:
        started = None
    return {
        "exists": True,
        "running": bool(state.get("Running")),
        "status": state.get("Status") or "unknown",
        "started_at": started,
        "restart_policy": policy.get("Name") or "no",
        "restart_count": state.get("RestartCount", 0),
        "health": (state.get("Health") or {}).get("Status"),
        "finished_at": parse_iso(state.get("FinishedAt"))
        if state.get("FinishedAt")
        else None,
    }


def load_sysfs(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("tt_sysfs_telemetry", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load sysfs telemetry from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def card_telemetry(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "source": "sysfs"}
    raw = str(cfg.get("sysfs_telemetry") or "").strip()
    if not raw:
        out["error"] = "sysfs_telemetry not configured"
        return out
    path = Path(raw)
    if not path.is_file():
        out["error"] = f"sysfs telemetry not found: {path}"
        return out
    try:
        mod = load_sysfs(path)
        snap = mod.snapshot()
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)[:200]
        return out
    devices = snap.get("device_info") or []
    out["ok"] = True
    out["time"] = snap.get("time")
    cards = []
    for dev in devices:
        tel = dev.get("telemetry") or {}
        board = dev.get("board_info") or {}
        cards.append(
            {
                "dev_id": board.get("dev_id"),
                "board_type": board.get("board_type"),
                "aiclk_mhz": tel.get("aiclk"),
                "power_w": tel.get("power"),
                "asic_temp_c": tel.get("asic_temperature"),
                "processes": dev.get("processes"),
            }
        )
    out["cards"] = cards
    if cards:
        out["aiclk_mhz"] = cards[0].get("aiclk_mhz")
        out["power_w"] = cards[0].get("power_w")
        out["asic_temp_c"] = cards[0].get("asic_temp_c")
    return out


def last_post_from_logs(container: str, since_sec: int) -> datetime | None:
    try:
        proc = run(
            ["docker", "logs", "-t", "--since", f"{since_sec}s", container],
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        return None
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    last: datetime | None = None
    for line in text.splitlines():
        m = POST_RE.search(line)
        if not m:
            continue
        dt = parse_iso(m.group("ts") + "Z")
        if dt and (last is None or dt > last):
            last = dt
    return last


def metrics_chat_total(host: str, port: int) -> tuple[float | None, bool]:
    """Return (completed POST /v1/chat/completions count, endpoint reachable)."""
    url = f"http://{host}:{port}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            reachable = 200 <= int(getattr(resp, "status", None) or resp.getcode()) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, False
    total = 0.0
    found = False
    for line in body.splitlines():
        if line.startswith("#") or "http_requests_total" not in line:
            continue
        if 'handler="/v1/chat/completions"' not in line:
            continue
        if "method=\"POST\"" not in line and "method='POST'" not in line:
            # still count all methods for this handler if method label missing
            if "method=" in line and "POST" not in line:
                continue
        try:
            total += float(line.rsplit(" ", 1)[-1])
            found = True
        except ValueError:
            continue
    return (total if found else None), reachable


def models_ready(host: str, port: int, timeout: float = 5.0) -> dict[str, Any]:
    url = f"http://{host}:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            code = int(getattr(resp, "status", None) or resp.getcode())
            ok = 200 <= code < 300
            return {"ok": ok, "status": code, "url": url}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": int(exc.code), "url": url, "error": str(exc)[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": None, "url": url, "error": str(exc)[:200]}


def first_model_id(host: str, port: int) -> str | None:
    url = f"http://{host}:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return None
    rows = data.get("data") if isinstance(data, dict) else None
    if not rows:
        return None
    mid = (rows[0] or {}).get("id")
    return str(mid) if mid else None


def chat_smoke(host: str, port: int, timeout: float = 60.0, model: str | None = None) -> dict[str, Any]:
    """One-token chat probe. Used only after a cold start, not in status."""
    model = (model or "").strip() or first_model_id(host, port)
    if not model:
        return {"ok": False, "status": None, "error": "no chat model configured or advertised"}
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "max_completion_tokens": 1,
            "temperature": 0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = int(getattr(resp, "status", None) or resp.getcode())
            return {"ok": 200 <= code < 300, "status": code}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": int(exc.code), "error": str(exc)[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": None, "error": str(exc)[:200]}


def pgrep_list(pattern: str) -> list[dict[str, str]]:
    proc = run(["pgrep", "-a", "-f", pattern], timeout=5)
    rows: list[dict[str, str]] = []
    if proc.returncode not in (0, 1):
        return rows
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        pid, _, cmd = line.partition(" ")
        if not pid.isdigit():
            continue
        # Ignore this tool and grep-like wrappers
        if "tens_llm.py" in cmd or "tens-llm " in cmd or "/tens-llm" in cmd:
            continue
        rows.append({"pid": pid, "cmd": cmd[:300]})
    return rows


def parse_patterns(value: str) -> list[str]:
    items: list[str] = []
    for part in str(value or "").replace("\n", ",").split(","):
        part = part.strip()
        if part:
            items.append(part)
    return items


def busy_blockers(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Processes that must finish before an idle-stop is allowed."""
    blockers: list[dict[str, str]] = []
    seen: set[str] = set()
    for pattern in parse_patterns(cfg.get("busy_process_patterns") or ""):
        for row in pgrep_list(pattern):
            if row["pid"] in seen:
                continue
            blockers.append({**row, "reason": f"pgrep:{pattern}"})
            seen.add(row["pid"])
    raw_re = str(cfg.get("busy_cmdline_regex") or "").strip()
    if raw_re:
        try:
            cre = re.compile(raw_re)
        except re.error as exc:
            blockers.append({"pid": "-", "cmd": f"invalid busy_cmdline_regex: {exc}", "reason": "config_error"})
            return blockers
        # Broad listing, then filter. Keep the pattern short in the pgrep.
        proc = run(["ps", "-ao", "pid=,args="], timeout=5)
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            pid, _, cmd = line.partition(" ")
            if not pid.isdigit():
                continue
            if "tens_llm.py" in cmd or "tens-llm " in cmd or "/tens-llm" in cmd:
                continue
            if pid in seen:
                continue
            if cre.search(cmd[:300]):
                blockers.append({"pid": pid, "cmd": cmd[:300], "reason": "cmdline_regex"})
                seen.add(pid)
    return blockers


def established_on_port(port: int) -> list[str]:
    """Established TCP connections involving the vLLM listen port."""
    proc = run(
        [
            "ss",
            "-H",
            "-tn",
            "state",
            "established",
            f"( dport = :{port} or sport = :{port} )",
        ],
        timeout=5,
    )
    if proc.returncode != 0:
        return []
    rows = []
    for line in (proc.stdout or "").splitlines():
        text = " ".join(line.split())
        if text:
            rows.append(text)
    return rows


def own_probe_connection(row: str, port: int) -> bool:
    """True if this looks like our own short localhost probe.

    Conservative: we do not filter these out. Kept as a helper for tests.
    """
    return f":{port}" in row and "127.0.0.1" in row


def write_planned_stop(cfg: dict[str, Any], reason: str) -> Path:
    path = Path(cfg["planned_stop_file"])
    path.write_text(
        "\n".join(
            [
                f"reason={reason}",
                f"stopped_at={iso(now_utc())}",
                f"container={cfg['container']}",
                f"idle_minutes={cfg['idle_minutes']}",
                "note=planned idle auto-stop; not a crash. External watchdogs should "
                "not docker start this container while this file exists.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def clear_planned_stop(cfg: dict[str, Any]) -> bool:
    path = Path(cfg["planned_stop_file"])
    if path.exists():
        path.unlink()
        return True
    return False


def planned_stop_present(cfg: dict[str, Any]) -> bool:
    return Path(cfg["planned_stop_file"]).exists()


def planned_stop_is_stale(cfg: dict[str, Any], data: dict[str, Any]) -> str:
    """Classify a planned-stop flag relative to the current container.

    Returns one of:
      absent             — no flag file
      planned            — flag present and the container is not running (expected)
      running_not_ready  — flag present, container running, /v1/models not 200 yet
      stale              — flag present, container running, /v1/models is 200
    """
    if not planned_stop_present(cfg):
        return "absent"
    if not data.get("running"):
        return "planned"
    models = data.get("models") or {}
    if models.get("ok"):
        return "stale"
    return "running_not_ready"


def clear_stale_planned_stop(
    cfg: dict[str, Any],
    data: dict[str, Any],
    *,
    dry_run: bool = False,
) -> str:
    """Clear a leftover planned-stop after an out-of-band start.

    An external supervisor may docker start the container without removing
    the flag (for example a scheduled quiet-window start). While the stale
    flag remains, crash-restore watchdogs skip restarts. This heals the flag
    once the API is ready; it never starts or stops the container.

    Returns an action: absent, planned, left_running_not_ready, would_clear,
    or cleared.
    """
    state = planned_stop_is_stale(cfg, data)
    if state == "stale":
        if dry_run:
            log_line(
                cfg,
                "dry-run: would clear stale planned-stop "
                "(container running and /v1/models 200)",
            )
            return "would_clear"
        if clear_planned_stop(cfg):
            data["planned_stop"] = False
            log_line(
                cfg,
                "cleared stale planned-stop: container is running and "
                "/v1/models returned 200",
            )
            return "cleared"
        return "absent"
    if state == "running_not_ready":
        log_line(
            cfg,
            "planned-stop present while container is running but "
            "/v1/models is not ready; leaving flag until the API returns 200",
        )
        return "left_running_not_ready"
    return state


def resolve_last_request(
    cfg: dict[str, Any],
    cst: dict[str, Any],
    state: dict[str, Any],
) -> tuple[datetime | None, str, float | None]:
    """Return (last_request, source, metrics_count)."""
    idle_floor = max(int(cfg["idle_minutes"]) * 60 + 1800, 3 * 3600)
    last_log = last_post_from_logs(cfg["container"], idle_floor) if cst.get("exists") else None
    metrics_count, metrics_ok = (None, False)
    if cst.get("running"):
        metrics_count, metrics_ok = metrics_chat_total(cfg["host"], cfg["port"])
    last_state = parse_iso(state.get("last_request_at"))
    last_count = state.get("chat_completions_total")
    source = "none"
    last = None
    if last_log:
        last, source = last_log, "docker_logs"
    if last_state and (last is None or last_state > last):
        last, source = last_state, "state_file"
    if (
        metrics_ok
        and metrics_count is not None
        and last_count is not None
        and metrics_count > float(last_count)
    ):
        # Counter moved; a request completed since the last snapshot.
        last, source = now_utc(), "metrics_counter"
    started = cst.get("started_at")
    if started and last and last < started:
        # Logs from a previous uptime; idle clock starts at this boot until a new POST.
        last, source = started, "container_started"
    return last, source, metrics_count


def minutes_idle(last: datetime | None, started: datetime | None) -> float | None:
    ref = last or started
    if ref is None:
        return None
    return max(0.0, (now_utc() - ref).total_seconds() / 60.0)


def in_flight(cfg: dict[str, Any]) -> dict[str, Any]:
    conns = established_on_port(int(cfg["port"]))
    return {
        "in_flight": bool(conns),
        "established": conns,
        "count": len(conns),
    }


def require_container(cfg: dict[str, Any]) -> str:
    name = str(cfg.get("container") or "").strip()
    if not name:
        raise SystemExit("error: set container= in config (existing Docker name only)")
    return name


def collect_status(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = {**cfg, "container": require_container(cfg)}
    info = inspect_container(cfg["container"])
    cst = container_status(info)
    state = load_state(cfg)
    last, source, metrics_count = resolve_last_request(cfg, cst, state)
    blockers = busy_blockers(cfg)
    flight = in_flight(cfg) if cst.get("running") else {"in_flight": False, "established": [], "count": 0}
    card = card_telemetry(cfg)
    idle = minutes_idle(last, cst.get("started_at"))
    models = None
    if cst.get("running"):
        models = models_ready(cfg["host"], cfg["port"])
    new_state = {
        **state,
        "updated_at": iso(now_utc()),
        "last_request_at": iso(last) if last else state.get("last_request_at"),
        "last_request_source": source,
        "chat_completions_total": metrics_count
        if metrics_count is not None
        else state.get("chat_completions_total"),
        "container_running": cst.get("running"),
    }
    save_state(cfg, new_state)
    return {
        "container": cfg["container"],
        "exists": cst["exists"],
        "running": cst["running"],
        "docker_status": cst["status"],
        "docker_health": cst.get("health"),
        "restart_policy": cst.get("restart_policy"),
        "started_at": iso(cst.get("started_at")),
        "started_at_pt": fmt_pt(cst.get("started_at")),
        "last_request_at": iso(last),
        "last_request_at_pt": fmt_pt(last),
        "last_request_source": source,
        "minutes_idle": None if idle is None else round(idle, 2),
        "idle_threshold_minutes": cfg["idle_minutes"],
        "models": models,
        "card": card,
        "busy_blockers": blockers,
        "in_flight": flight,
        "planned_stop": planned_stop_present(cfg),
        "watcher_enabled": bool(cfg["enabled"]),
        "checked_at_pt": fmt_pt(now_pt()),
    }


def print_status(data: dict[str, Any], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
        return
    card = data.get("card") or {}
    models = data.get("models") or {}
    flight = data.get("in_flight") or {}
    print(f"container:     {data.get('container')}")
    print(f"running:       {data.get('running')}  (docker={data.get('docker_status')}, health={data.get('docker_health')} — ignore Docker health unless it probes the API port)")
    print(f"restart policy:{data.get('restart_policy')}  (stop will not auto-restart)")
    print(f"started:       {data.get('started_at_pt')}")
    print(f"last request:  {data.get('last_request_at_pt')}  (via {data.get('last_request_source')})")
    idle = data.get("minutes_idle")
    thresh = data.get("idle_threshold_minutes")
    print(f"idle:          {idle if idle is not None else 'unknown'} min  (stop after {thresh} min)")
    if models:
        print(f"/v1/models:    {'ready' if models.get('ok') else 'not ready'}  status={models.get('status')}")
    print(
        f"card:          aiclk={card.get('aiclk_mhz')} MHz  power={card.get('power_w')} W  "
        f"temp={card.get('asic_temp_c')} C"
    )
    blockers = data.get("busy_blockers") or []
    if blockers:
        print("busy gates:    BUSY — will not idle-stop")
        for row in blockers:
            print(f"  - pid {row['pid']} [{row['reason']}] {row['cmd']}")
    else:
        print("busy gates:    no matching processes")
    if flight.get("in_flight"):
        print(f"in-flight:     yes ({flight.get('count')} established TCP connection(s) on :20000)")
    else:
        print("in-flight:     no established TCP connections on :20000")
    print(f"planned-stop:  {data.get('planned_stop')}")
    print(f"watcher:       enabled={data.get('watcher_enabled')}  (timer may be installed but disabled)")
    print(f"checked:       {data.get('checked_at_pt')}")


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    data = collect_status(cfg)
    stale_action = clear_stale_planned_stop(cfg, data, dry_run=bool(args.dry_run))
    print_status(data, as_json=args.json)
    if stale_action == "cleared" and not args.json:
        print(
            "cleared stale planned-stop flag "
            "(container is running and /v1/models returned 200)"
        )
    elif stale_action == "would_clear" and not args.json:
        print(
            "dry-run: would clear stale planned-stop "
            "(container is running and /v1/models returned 200)"
        )
    return 0 if data.get("exists") else 2


def cmd_ensure_up(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    timeout = int(args.timeout if args.timeout is not None else cfg["ensure_up_timeout_sec"])
    dry = bool(args.dry_run)
    info = inspect_container(cfg["container"])
    cst = container_status(info)
    if not cst["exists"]:
        print(
            f"error: container {cfg['container']} does not exist. "
            "ensure-up will only docker start the existing container; it will never recreate it.",
            file=sys.stderr,
        )
        return 2
    if cst["running"]:
        ready = models_ready(cfg["host"], cfg["port"])
        if ready.get("ok"):
            if dry:
                print("dry-run: already ready (GET /v1/models returned 200); would clear planned-stop if present")
                return 0
            cleared = clear_planned_stop(cfg)
            log_line(cfg, f"ensure-up already ready cleared_planned_stop={cleared}")
            print("already ready: GET /v1/models returned 200")
            if cleared:
                print("cleared planned-stop flag")
            return 0
        print("container is running but /v1/models is not ready yet; waiting...")
    if dry:
        print(
            f"dry-run: would docker start {cfg['container']} and poll "
            f"http://{cfg['host']}:{cfg['port']}/v1/models for up to {timeout}s"
        )
        print("dry-run: would clear the planned-stop flag after a successful start")
        return 0
    # Clear the planned-stop flag before start so this is treated as intentional work.
    clear_planned_stop(cfg)
    if not cst["running"]:
        proc = run(["docker", "start", cfg["container"]], timeout=120)
        log_line(
            cfg,
            f"ensure-up docker start rc={proc.returncode} err={(proc.stderr or proc.stdout or '')[:200]}",
        )
        if proc.returncode != 0:
            print(
                f"error: docker start failed: {(proc.stderr or proc.stdout or '').strip()[:400]}",
                file=sys.stderr,
            )
            return 1
        print(f"started existing container {cfg['container']} (not recreated)")
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = models_ready(cfg["host"], cfg["port"])
        if last.get("ok"):
            smoke_needed = bool(cfg["chat_smoke"]) and not args.no_smoke
            if smoke_needed and not cst["running"]:
                smoke = chat_smoke(cfg["host"], cfg["port"], model=str(cfg.get("chat_model") or ""))
                last["chat_smoke"] = smoke
                if not smoke.get("ok"):
                    time.sleep(5)
                    continue
            print(
                f"ready: GET /v1/models returned 200 after wait "
                f"(timeout budget {timeout}s)"
            )
            log_line(cfg, "ensure-up ready")
            return 0
        time.sleep(5)
    print(
        f"error: timed out after {timeout}s waiting for GET /v1/models to return 200 "
        f"(last={last})",
        file=sys.stderr,
    )
    log_line(cfg, f"ensure-up timeout after {timeout}s last={last}")
    return 1


def can_stop(cfg: dict[str, Any], data: dict[str, Any] | None = None) -> tuple[bool, str, dict[str, Any]]:
    data = data or collect_status(cfg)
    if not data.get("running"):
        return False, "already_stopped", data
    blockers = data.get("busy_blockers") or []
    if blockers:
        return False, "busy_process", data
    if (data.get("in_flight") or {}).get("in_flight"):
        return False, "request_in_flight", data
    idle = data.get("minutes_idle")
    if idle is None:
        return False, "idle_unknown", data
    if idle < float(cfg["idle_minutes"]):
        return False, "below_threshold", data
    return True, "idle_threshold_met", data


def cmd_stop(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    dry = bool(args.dry_run)
    timeout = int(args.timeout if args.timeout is not None else cfg["stop_timeout_sec"])
    # Force-stop from the CLI still refuses factory/in-flight unless --force
    data = collect_status(cfg)
    if not data.get("running"):
        print(f"already stopped: {cfg['container']}")
        return 0
    blockers = data.get("busy_blockers") or []
    flight = data.get("in_flight") or {}
    if blockers and not args.force:
        prefix = "dry-run: would refuse" if dry else "refusing"
        print(f"{prefix} to stop: a configured busy-process gate is running", file=sys.stderr)
        for row in blockers:
            print(f"  pid {row['pid']} [{row['reason']}] {row['cmd']}", file=sys.stderr)
        return 0 if dry else 3
    if flight.get("in_flight") and not args.force:
        prefix = "dry-run: would refuse" if dry else "refusing"
        print(
            f"{prefix} to stop: {flight.get('count')} established TCP connection(s) on :{cfg['port']}",
            file=sys.stderr,
        )
        return 0 if dry else 3
    if dry:
        print(
            f"dry-run: would write {cfg['planned_stop_file']} then "
            f"docker stop -t {timeout} {cfg['container']}"
        )
        return 0
    write_planned_stop(cfg, reason="manual-stop" if args.force else "cli-stop")
    proc = run(["docker", "stop", "-t", str(timeout), cfg["container"]], timeout=timeout + 60)
    log_line(cfg, f"stop rc={proc.returncode} timeout={timeout}")
    if proc.returncode != 0:
        print(
            f"error: docker stop failed: {(proc.stderr or proc.stdout or '').strip()[:400]}",
            file=sys.stderr,
        )
        return 1
    print(f"stopped {cfg['container']} (planned-stop flag left at {cfg['planned_stop_file']})")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    dry = bool(args.dry_run)
    data = collect_status(cfg)
    stale_action = clear_stale_planned_stop(cfg, data, dry_run=dry)
    allowed, reason, data = can_stop(cfg, data)
    idle = data.get("minutes_idle")
    summary = (
        f"watch enabled={cfg['enabled']} dry_run={dry} running={data.get('running')} "
        f"idle_min={idle} threshold={cfg['idle_minutes']} reason={reason} "
        f"busy={len(data.get('busy_blockers') or [])} "
        f"in_flight={(data.get('in_flight') or {}).get('count', 0)} "
        f"stale_planned_stop={stale_action}"
    )
    log_line(cfg, summary)
    print(summary)
    if stale_action == "cleared":
        print(
            "cleared stale planned-stop flag "
            "(container is running and /v1/models returned 200)"
        )
    elif stale_action == "would_clear":
        print(
            "dry-run: would clear stale planned-stop "
            "(container is running and /v1/models returned 200)"
        )
    if reason != "idle_threshold_met":
        print(f"no stop: {reason}")
        return 0
    if not cfg["enabled"]:
        print(
            "would stop after idle threshold, but config enabled=false — leaving container running"
        )
        return 0
    if dry:
        print(
            f"dry-run: would write planned-stop and docker stop -t {cfg['stop_timeout_sec']} "
            f"{cfg['container']}"
        )
        return 0
    write_planned_stop(cfg, reason="idle-auto-stop")
    proc = run(
        ["docker", "stop", "-t", str(cfg["stop_timeout_sec"]), cfg["container"]],
        timeout=int(cfg["stop_timeout_sec"]) + 60,
    )
    log_line(cfg, f"idle-stop rc={proc.returncode}")
    if proc.returncode != 0:
        print(
            f"error: docker stop failed: {(proc.stderr or proc.stdout or '').strip()[:400]}",
            file=sys.stderr,
        )
        return 1
    print(f"stopped {cfg['container']} after {idle} idle minutes")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Status, start, and idle-stop for the existing gpt-oss vLLM container"
    )
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--json", action="store_true", help="JSON output for status")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would happen; never docker start/stop",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("status", help="Show running state, last request, idle time, card telemetry")
    sp.set_defaults(func=cmd_status)

    ep = sub.add_parser("ensure-up", help="docker start existing container; wait for /v1/models 200")
    ep.add_argument("--timeout", type=int, default=None, help="Seconds to wait (default 900)")
    ep.add_argument("--no-smoke", action="store_true", help="Do not send a 1-token chat after a cold start")
    ep.set_defaults(func=cmd_ensure_up)

    tp = sub.add_parser("stop", help="Graceful docker stop (refuses factory/in-flight unless --force)")
    tp.add_argument("--timeout", type=int, default=None, help="docker stop -t seconds (default 180)")
    tp.add_argument("--force", action="store_true", help="Stop even if factory or in-flight is detected")
    tp.set_defaults(func=cmd_stop)

    wp = sub.add_parser("watch", help="One-shot idle check (used by the systemd timer)")
    wp.set_defaults(func=cmd_watch)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    # Accept --dry-run before or after the subcommand. argparse otherwise only
    # honors parent flags that appear before the subcommand.
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    args = parser.parse_args(argv)
    args.dry_run = dry
    try:
        return int(args.func(args))
    except subprocess.TimeoutExpired as exc:
        print(f"error: command timed out: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
