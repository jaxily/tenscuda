"""Offline tests for idle auto-stop planned-stop self-heal.

No Docker, no live container, and no Tenstorrent card required. The tests
use a temporary planned-stop path so they never touch a live flag file.
"""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path


def _load_tens_llm():
    here = Path(__file__).resolve().parent
    candidates = [
        here / "tens_llm.py",
        here.parent / "tools" / "idle-autostop" / "tens_llm.py",
        here.parent.parent / "tools" / "idle-autostop" / "tens_llm.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("tens_llm_under_test", path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load {path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("tens_llm.py not found next to this test or under tools/idle-autostop")


tl = _load_tens_llm()


class ClearStalePlannedStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.flag = self.tmp / "planned-stop"
        self.log = self.tmp / "idle-watcher.log"
        self.cfg = {
            "planned_stop_file": str(self.flag),
            "log_file": str(self.log),
            "container": "tt-model-gpt-oss-20b-blackhole-fast-p150",
            "idle_minutes": 60,
            "enabled": False,
            "stop_timeout_sec": 180,
        }

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write_flag(self) -> None:
        self.flag.write_text("reason=idle-auto-stop\n", encoding="utf-8")

    def _ready(self, running: bool = True, models_ok: bool = True) -> dict:
        models = {"ok": models_ok, "status": 200 if models_ok else None}
        return {
            "exists": True,
            "running": running,
            "models": models,
            "planned_stop": self.flag.exists(),
            "minutes_idle": 5,
            "idle_threshold_minutes": 60,
            "factory_blockers": [],
            "busy_blockers": [],
            "in_flight": {"in_flight": False, "count": 0, "established": []},
        }

    def test_clears_stale_flag_when_running_and_ready(self) -> None:
        self._write_flag()
        data = self._ready()
        action = tl.clear_stale_planned_stop(self.cfg, data)
        self.assertEqual(action, "cleared")
        self.assertFalse(self.flag.exists())
        self.assertFalse(data["planned_stop"])
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("cleared stale planned-stop", log)
        self.assertIn("/v1/models returned 200", log)

    def test_dry_run_does_not_delete_flag(self) -> None:
        self._write_flag()
        data = self._ready()
        action = tl.clear_stale_planned_stop(self.cfg, data, dry_run=True)
        self.assertEqual(action, "would_clear")
        self.assertTrue(self.flag.exists())
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("dry-run: would clear stale planned-stop", log)

    def test_leaves_flag_when_running_but_api_not_ready(self) -> None:
        self._write_flag()
        data = self._ready(models_ok=False)
        action = tl.clear_stale_planned_stop(self.cfg, data)
        self.assertEqual(action, "left_running_not_ready")
        self.assertTrue(self.flag.exists())
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("leaving flag until the API returns 200", log)

    def test_leaves_flag_when_container_is_stopped(self) -> None:
        self._write_flag()
        data = self._ready(running=False)
        data["models"] = None
        action = tl.clear_stale_planned_stop(self.cfg, data)
        self.assertEqual(action, "planned")
        self.assertTrue(self.flag.exists())
        self.assertFalse(self.log.exists())

    def test_noop_when_flag_absent(self) -> None:
        data = self._ready()
        data["planned_stop"] = False
        action = tl.clear_stale_planned_stop(self.cfg, data)
        self.assertEqual(action, "absent")
        self.assertFalse(self.flag.exists())
        self.assertFalse(self.log.exists())

    def test_cmd_watch_clears_stale_flag_without_stopping(self) -> None:
        self._write_flag()
        status = self._ready()

        def fake_collect(_cfg):
            return dict(status)

        original_collect = tl.collect_status
        original_load = tl.load_config
        original_run = tl.run
        tl.collect_status = fake_collect  # type: ignore[assignment]
        tl.load_config = lambda _path: self.cfg  # type: ignore[assignment]
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            raise AssertionError(f"watch must not invoke a subprocess, got {cmd}")

        tl.run = fake_run  # type: ignore[assignment]
        try:
            ns = argparse.Namespace(config=str(self.tmp / "config"), dry_run=False)
            rc = tl.cmd_watch(ns)
        finally:
            tl.collect_status = original_collect
            tl.load_config = original_load
            tl.run = original_run
        self.assertEqual(rc, 0)
        self.assertFalse(self.flag.exists())
        self.assertEqual(calls, [])
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("stale_planned_stop=cleared", log)
        self.assertIn("cleared stale planned-stop", log)

    def test_cmd_watch_dry_run_leaves_flag(self) -> None:
        self._write_flag()
        status = self._ready()
        original_collect = tl.collect_status
        original_load = tl.load_config
        tl.collect_status = lambda _cfg: dict(status)  # type: ignore[assignment]
        tl.load_config = lambda _path: self.cfg  # type: ignore[assignment]
        try:
            ns = argparse.Namespace(config=str(self.tmp / "config"), dry_run=True)
            rc = tl.cmd_watch(ns)
        finally:
            tl.collect_status = original_collect
            tl.load_config = original_load
        self.assertEqual(rc, 0)
        self.assertTrue(self.flag.exists())
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("stale_planned_stop=would_clear", log)

    def test_cmd_status_clears_stale_flag(self) -> None:
        self._write_flag()
        status = self._ready()
        original_collect = tl.collect_status
        original_load = tl.load_config
        tl.collect_status = lambda _cfg: dict(status)  # type: ignore[assignment]
        tl.load_config = lambda _path: self.cfg  # type: ignore[assignment]
        try:
            ns = argparse.Namespace(config=str(self.tmp / "config"), dry_run=False, json=True)
            rc = tl.cmd_status(ns)
        finally:
            tl.collect_status = original_collect
            tl.load_config = original_load
        self.assertEqual(rc, 0)
        self.assertFalse(self.flag.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
