# Idle auto-stop for a local vLLM container

Optional helper that can `docker stop` an **existing** OpenAI-compatible vLLM (or tt-model) container after N minutes with no chat requests, so a Tenstorrent card can drop from a busy high clock to its idle clock. `tens-llm ensure-up` starts the **same** container again when work arrives.

This tool never recreates the container, never changes its Docker restart policy, and never touches firmware or kernel drivers. The watcher is **disabled** until you flip `enabled=true` in your local `config` and enable the systemd user timer.

## Setup

```bash
cd tools/idle-autostop
cp config.example config
# Edit config: container name, port, and any busy-process gates
./tens-llm status
./tens-llm watch --dry-run
```

Do not commit your `config`, `state.json`, `planned-stop` flag, or logs.

## How it works

- **Last request time** comes from `docker logs -t` lines for `POST /v1/chat/completions` (written when a request finishes), persisted in `state.json`.
- **Backup:** if `GET :{port}/metrics` exports `http_requests_total` for `/v1/chat/completions` and the counter rises, last-request is set to now. Some vLLM builds omit a running/waiting gauge.
- **Idle clock floor:** the container's `StartedAt`. Logs from a previous uptime do not count.
- **In-flight:** established TCP connections on the configured API port. Access logs only appear when a request completes, so a long generation is detected by the open connection.
- **Ready** for `ensure-up` means `GET /v1/models` returns 200. Docker's own health flag is ignored unless you know it probes that same API port (some images probe a different port). Default wait is 900 seconds. After a start this tool issued, it can also require a 1-token chat 200 (`chat_smoke=true`; pass `--no-smoke` to skip).

## Safety gates

`watch` (and `stop` without `--force`) will not stop the container when:

1. `enabled=false` in `config` (watch logs the decision and exits).
2. A process matches `busy_process_patterns` (`pgrep -f`) or `busy_cmdline_regex`.
3. There is an established TCP connection on the API port (request in flight).
4. Idle time is below `idle_minutes`, or last-request time cannot be determined.

`ensure-up` is idempotent: exit 0 once `GET /v1/models` returns 200, exit nonzero after `ensure_up_timeout_sec`. It only runs `docker start` on the existing container name. If the container is missing, it refuses rather than creating a new one.

Before a real stop, the tool writes a `planned-stop` flag file. `ensure-up` clears it. While that file exists, a container that is down is a **planned idle stop**, not a crash. External health watchdogs that would `docker start` on a failed health check should honor this flag.

`watch` and `status` also self-heal a leftover flag: if the container is running and `GET /v1/models` returns 200 while `planned-stop` still exists (for example an external scheduler ran `docker start` without clearing the flag), the flag is deleted and the event is logged. If the container is up but the API is not ready yet, the flag is left until a later tick. `--dry-run` logs the decision and does not delete the file.

`--dry-run` prints the decision and never starts or stops anything.

## Commands

```bash
./tens-llm status
./tens-llm status --json
./tens-llm watch --dry-run
./tens-llm stop --dry-run
./tens-llm ensure-up --dry-run

# Live forms, only after you have set enabled=true and reviewed the gates
./tens-llm ensure-up          # docker start + wait (default 900s)
./tens-llm stop               # refuses if a busy gate or in-flight request is detected
```

## Factory / job-runner integration

Call this at the **start of each job or tick**, before inference:

```bash
/path/to/tools/idle-autostop/tens-llm ensure-up
```

That is the preferred path: idempotent, honors the timeout, and clears `planned-stop` so a planned idle stop is not treated as a crash.

Alternative: a cron or systemd pre-start before a known work window:

```bash
# example only — not installed
0 21 * * * /path/to/tools/idle-autostop/tens-llm ensure-up
```

Do not rely on Docker restart policy (often `no` for a manually served container) and do not recreate the container with `docker run` or `tt serve`.

Set `busy_process_patterns` and/or `busy_cmdline_regex` to the job runner you want to protect (any matching process blocks an idle-stop).

## Enable

1. Job runners should call `tens-llm ensure-up` before they need the server.
2. Teach any crash/health watchdog to skip `docker start` while `planned-stop` exists, before you put that watchdog in live mode.
3. Copy and edit `config`, then flip the flag:

```bash
sed -i 's/^enabled=false/enabled=true/' config
```

4. Install the user timer (disabled until you enable it). Edit `INSTALL_DIR` in the unit templates first:

```bash
install -d ~/.config/systemd/user
cp systemd/tens-llm-idle.service systemd/tens-llm-idle.timer ~/.config/systemd/user/
# replace INSTALL_DIR in the service file with this directory's absolute path
systemctl --user daemon-reload
systemctl --user enable --now tens-llm-idle.timer
systemctl --user list-timers tens-llm-idle.timer --no-pager
```

Optional: `loginctl enable-linger "$USER"` so the timer survives logout (may require root).

`enabled=false` is a second interlock: even a manual `systemctl --user start tens-llm-idle.service` will not stop the container.

## Rollback

```bash
systemctl --user disable --now tens-llm-idle.timer
systemctl --user stop tens-llm-idle.service 2>/dev/null || true
rm -f ~/.config/systemd/user/tens-llm-idle.service ~/.config/systemd/user/tens-llm-idle.timer
systemctl --user daemon-reload
sed -i 's/^enabled=true/enabled=false/' config
rm -f planned-stop
# If the server was left stopped and work needs it:
./tens-llm ensure-up
```

This tool does not change Docker restart policy, firmware, or drivers, so there is nothing else to roll back.

## Layout

- `tens-llm` / `tens_llm.py` — CLI
- `config.example` — copy to `config`; `enabled=false` by default
- `systemd/` — user unit and timer templates (`INSTALL_DIR` placeholder)
- `logs/idle-watcher.log` — created on first status/watch (gitignored)
- `state.json` — last request snapshot (gitignored)
- `planned-stop` — created only when a real stop happens (gitignored)
- `test_idle_autostop_stale_flag.py` — offline unit tests for stale planned-stop self-heal
