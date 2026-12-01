# Packaging

## UpTens Monitor (`.deb`)

Builds an Ubuntu/Debian package for the card monitor GUI (`uptens`) only — not the full
TensCUDA/TT-XLA compat stack.

```bash
# on Ubuntu 24.04 (e.g. the card host)
bash scripts/build_monitor_deb.sh
# → dist/tenscuda-monitor_0.1.0_all.deb

sudo apt install ./dist/tenscuda-monitor_0.1.0_all.deb
# or: sudo dpkg -i dist/tenscuda-monitor_0.1.0_all.deb
```

Then open **UpTens Monitor** from Activities, or run `uptens`.
Terminal UI (SSH-friendly): `uptens --tty`.

Tok/s / model activity requires TensCUDA on the same machine (activity JSONL under `~/.cache/tenscuda/`).
MiniMax video jobs are polled from `MINIMAX_URL` (default `http://127.0.0.1:20000`).
Card temp/power/clock work from sysfs alone.
