# P150a: `Failed to set initial power state: -121`

## Symptom

On a Blackhole **p150a** with KMD **2.11.x** / **2.12.x** and firmware bundle **18.10.0.0**, the kernel log repeats:

```text
tenstorrent 0000:XX:00.0: Failed to set initial power state: -121
```

`-121` is `EREMOTEIO`. In a ~12h window on a quiet host this fired on the order of **~200 times** (once per non–power-aware `open()` of `/dev/tenstorrent/N`, e.g. tooling that opens the char device without `O_APPEND`).

Card telemetry while idle typically stayed around **~82–83 W**, **~69 °C**, AICLK **1350 MHz**. That power level is near Tenstorrent’s published Blackhole idle guidance (~**75 W** typical); this issue is primarily log spam / failed ARC power messaging, not proof that the card is “stuck” outside normal idle draw.

## Root cause

1. On `open()` of a device file **without** `O_APPEND` (“legacy” / non–power-aware client), KMD calls `tenstorrent_set_aggregated_power_state()`, which sends an ARC **`POWER_SETTING`** message to chip management firmware.
2. On firmware bundle **18.10.0.0**, that message fails with **`-EREMOTEIO` (−121)**. KMD logs the warning and continues; the device stays in the firmware-default power posture.
3. Official release notes for Wormhole document `power_policy=0` as the way to suppress “Failed to set initial power state” when CMFW is too old for driver-managed power. On Blackhole with KMD **2.11 / 2.12**, `power_policy=0` correctly skips **probe** and **close** aggregation, but the **open-path** check does **not** consult `power_policy` — so the warning still fires on every legacy `open()`.

Relevant stock open-path condition (KMD 2.11.0 `chardev.c`):

```c
if (!power_aware && !tt_dev->detached && !tt_dev->needs_hw_init) {
    ret = tenstorrent_set_aggregated_power_state(tt_dev);
    if (ret < 0)
        dev_warn(..., "Failed to set initial power state: %d\n", ret);
}
```

## Smallest fix applied on tens

Prefer module policy + a one-line KMD gate (no firmware flash required for silencing −121):

1. Persist `power_policy=0`:

   ```bash
   # /etc/modprobe.d/tenstorrent-power.conf
   options tenstorrent power_policy=0
   ```

   (Also shipped as [`patches/tenstorrent-power.conf`](../../patches/tenstorrent-power.conf).)

2. Patch KMD so the open-path respects `power_policy` (see [`patches/tt-kmd-2.11.0-open-power-policy.patch`](../../patches/tt-kmd-2.11.0-open-power-policy.patch)):

   ```c
   if (power_policy && !power_aware && !tt_dev->detached && !tt_dev->needs_hw_init) {
   ```

3. Rebuild/reinstall the DKMS module for the running kernel and reload with `power_policy=0` (host must have no holders of `/dev/tenstorrent/*`; stop model containers first). Do **not** leave a second factory/extract loop running while reloading.

Upstream-oriented copy of the same one-liner should be rebased onto current `tenstorrent/tt-kmd` `main` (the open-path bug remains in 2.12.x / main as of this write-up).

## Before / after (tens, 2026-11-28)

| Metric | Before | After |
|--------|--------|-------|
| KMD | 2.11.0 stock, `power_policy=Y` | 2.11.0 + open-path patch, `power_policy=N` |
| FW bundle | 18.10.0.0 | unchanged |
| −121 in ~12h / on open storm | ~207 / every legacy open | **0** (15 opens + gpt-oss start) |
| Idle power | ~82 W | ~83 W |
| AICLK | 1350 MHz | 1350 MHz |
| gpt-oss chat `:20000` | — | HTTP **200**, then stopped for quiet window |

Idle watts/AICLK did **not** drop: silencing −121 does not by itself enable firmware clock-down. True low-power idle needs working ARC power-setting support (newer CMFW / pairing per Tenstorrent docs). Expect ~75 W-class idle on Blackhole even when healthy.

## Rollback

1. Restore stock `chardev.c` (or reinstall `tenstorrent-dkms` from the distro package without the local patch).
2. Remove `/etc/modprobe.d/tenstorrent-power.conf`.
3. `dkms build/install --force` for `tenstorrent/2.11.0` on the running kernel, then `rmmod tenstorrent && modprobe tenstorrent` (default `power_policy=Y`).
4. Firmware was never changed; no FW rollback.

## Credit

Found and fixed by Jake Johnson ([jaxily.com](https://jaxily.com)) while running gpt-oss-20b on a Blackhole p150a.

## References

- tt-kmd release notes (Wormhole): `power_policy=0` vs “Failed to set initial power state” when CMFW is too old.
- Tenstorrent Blackhole FAQ: typical idle ≈ 75 W.
- Local patch: [`patches/tt-kmd-2.11.0-open-power-policy.patch`](../../patches/tt-kmd-2.11.0-open-power-policy.patch).
