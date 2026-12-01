"""Offline tests for the card monitor (no GTK, no Tenstorrent hardware required)."""
from __future__ import annotations

import json
import os

from monitor import activity, sysfs


def test_activity_emit_and_latest(tmp_path, monkeypatch):
    path = tmp_path / "activity.jsonl"
    monkeypatch.setattr(activity, "ACTIVITY_PATH", str(path))
    monkeypatch.setattr(activity, "ACTIVITY_DIR", str(tmp_path))
    activity.emit("loading", model="HuggingFaceTB/SmolLM2-135M-Instruct", params="135M")
    activity.emit("decoding", model="HuggingFaceTB/SmolLM2-135M-Instruct", tok_s=4.2)
    row = activity.latest(max_age_s=60)
    assert row is not None
    assert row["phase"] == "decoding"
    assert row["tok_s"] == 4.2
    text = activity.format_workload(row)
    assert "Decoding" in text
    assert "4.2 tok/s" in text
    assert "SmolLM2-135M-Instruct" in text
    assert activity.format_workload(None) == "Idle"
    assert path.exists()
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["phase"] == "loading"


def test_sysfs_snapshot_keys():
    snap = sysfs.snapshot()
    for key in ("temp_c", "power_w", "aiclk_mhz", "ram_used_gib", "ram_total_gib",
                "device_present", "card_type", "architecture", "kmd"):
        assert key in snap


def test_architecture_label():
    assert "Tensix" in sysfs.architecture_label("Blackhole P150a")
    assert sysfs.architecture_label(None) == "—"


def test_activity_emit_never_raises(monkeypatch):
    monkeypatch.setattr(activity, "ACTIVITY_DIR", "/proc/does-not-exist-tenscuda")
    monkeypatch.setattr(activity, "ACTIVITY_PATH", "/proc/does-not-exist-tenscuda/x.jsonl")
    activity.emit("idle")  # must not raise


def test_latest_tok_s(tmp_path, monkeypatch):
    path = tmp_path / "activity.jsonl"
    monkeypatch.setattr(activity, "ACTIVITY_PATH", str(path))
    monkeypatch.setattr(activity, "ACTIVITY_DIR", str(tmp_path))
    assert activity.latest_tok_s() is None
    activity.emit("decoding", model="HuggingFaceTB/SmolLM2-135M-Instruct", tok_s=17.2, params="135M")
    assert activity.latest_tok_s() == 17.2
    info = activity.latest_decode()
    assert info["model"] == "SmolLM2-135M-Instruct"
    assert info["params"] == "135M"
    activity.emit("idle", tok_s=17.2)
    assert activity.latest_tok_s() is None


def test_short_model_name_strips_hf_snapshot_hash():
    path = (
        "/home/jake/.cache/huggingface/hub/"
        "models--HuggingFaceTB--SmolLM2-135M-Instruct/"
        "snapshots/fe8a4eaabc123def4567890abcdef1234567890"
    )
    assert activity.short_model_name(path) == "SmolLM2-135M-Instruct"
    assert activity.short_model_name("fe8a4eaabc123def4567890abcdef1234567890") is None
    assert activity.short_model_name("HuggingFaceTB/SmolLM2-135M-Instruct") == "SmolLM2-135M-Instruct"


def test_format_workload_video_progress():
    text = activity.format_workload(
        {
            "phase": "denoising",
            "kind": "video",
            "model": "MiniMax-H3",
            "progress": 0.08,
            "step": 0,
            "total_steps": 8,
            "mode": "fl2va",
        }
    )
    assert "Denoising" in text
    assert "MiniMax-H3" in text
    assert "8%" in text
    assert "step 0/8" in text
    assert "fl2va" in text


def test_latest_chart_prefers_minimax(monkeypatch):
    monkeypatch.setattr(
        activity,
        "latest_workload",
        lambda max_age_s=120.0: {
            "phase": "denoising",
            "kind": "video",
            "model": "MiniMax-H3",
            "progress": 0.25,
            "step": 2,
            "total_steps": 8,
        },
    )
    chart = activity.latest_chart()
    assert chart is not None
    assert chart["mode"] == "video"
    assert chart["value"] == 25.0
    assert chart["title"] == "Gen progress"


def test_format_workload_gpt_oss():
    text = activity.format_workload(
        {
            "phase": "gpt-oss serving",
            "kind": "gpt_oss",
            "model": "gpt-oss",
            "concurrency": 2,
            "rate": 5.2,
            "rate_unit": "req/min",
            "in_flight": 1,
        }
    )
    assert text.startswith("gpt-oss serving")
    assert "c=2" in text
    assert "5.2 req/min" in text
    assert "in flight: 1" in text


def test_latest_chart_gpt_oss_req_min(monkeypatch):
    monkeypatch.setattr(
        activity,
        "latest_workload",
        lambda max_age_s=120.0: {
            "phase": "gpt-oss serving",
            "kind": "gpt_oss",
            "model": "gpt-oss",
            "rate": 4.8,
            "rate_unit": "req/min",
            "in_flight": 2,
        },
    )
    chart = activity.latest_chart()
    assert chart is not None
    assert chart["mode"] == "decode"
    assert chart["unit"] == "req/min"
    assert chart["title"] == "req/min"
    assert chart["value"] == 4.8
    assert chart["in_flight"] == 2


def test_gpt_oss_probe_metrics_and_graphrag(monkeypatch):
    from monitor import gpt_oss

    gpt_oss.reset_cache()
    metrics_a = (
        'http_requests_total{handler="/v1/chat/completions",method="POST",status="2xx"} 100.0\n'
        "vllm:num_requests_running 2.0\n"
        "vllm:generation_tokens_total 1000.0\n"
    )
    metrics_b = (
        'http_requests_total{handler="/v1/chat/completions",method="POST",status="2xx"} 103.0\n'
        "vllm:num_requests_running 1.0\n"
        "vllm:generation_tokens_total 1300.0\n"
    )
    state = {"n": 0}

    def fake_get(path: str, timeout: float = 0.35):
        assert path == "/metrics"
        state["n"] += 1
        return metrics_a if state["n"] == 1 else metrics_b

    monkeypatch.setattr(gpt_oss, "_get_text", fake_get)
    monkeypatch.setattr(gpt_oss, "_docker_chat_count_since", lambda seconds=30.0: 0)
    monkeypatch.setattr(gpt_oss, "_ragmd_graphrag_concurrency", lambda: 2)
    monkeypatch.setattr(gpt_oss.time, "time", lambda: 1000.0)
    row1 = gpt_oss.probe(force=True)
    assert row1 is not None
    assert row1["kind"] == "gpt_oss"
    assert row1["concurrency"] == 2
    assert row1["in_flight"] == 2
    # First sample has no rate yet.
    assert row1["tok_s"] is None

    # Keep metrics history; only expire the 4s result cache.
    gpt_oss._CACHE["at"] = 0.0
    gpt_oss._CACHE["row"] = None
    monkeypatch.setattr(gpt_oss.time, "time", lambda: 1004.0)
    row2 = gpt_oss.probe(force=True)
    assert row2 is not None
    assert row2["tok_s"] is not None
    assert abs(row2["tok_s"] - 75.0) < 0.01  # 300 tokens / 4s
    assert row2["rate_unit"] == "tok/s"
    assert row2["in_flight"] == 1


def test_gpt_oss_falls_back_to_req_min(monkeypatch):
    from monitor import gpt_oss

    gpt_oss.reset_cache()
    metrics = (
        'http_requests_total{handler="/v1/chat/completions",method="POST",status="2xx"} 530.0\n'
    )
    monkeypatch.setattr(gpt_oss, "_get_text", lambda path, timeout=0.35: metrics)
    monkeypatch.setattr(gpt_oss, "_docker_chat_count_since", lambda seconds=30.0: 3)
    monkeypatch.setattr(gpt_oss, "_ragmd_graphrag_concurrency", lambda: None)
    monkeypatch.setattr(gpt_oss.time, "time", lambda: 2000.0)
    row = gpt_oss.probe(force=True)
    assert row is not None
    assert row["rate_unit"] == "req/min"
    assert row["req_per_min"] == 6.0  # 3 hits in 30s → 6/min
    assert "gpt-oss serving" in activity.format_workload(row)


def test_latest_workload_prefers_gpt_oss_over_jsonl(monkeypatch):
    monkeypatch.setattr(
        "monitor.minimax.fetch_live",
        lambda: None,
    )
    monkeypatch.setattr(
        "monitor.gpt_oss.fetch_live",
        lambda: {
            "phase": "gpt-oss serving",
            "kind": "gpt_oss",
            "model": "gpt-oss",
            "rate": 5.0,
            "rate_unit": "req/min",
        },
    )
    monkeypatch.setattr(activity, "latest", lambda max_age_s=120.0: {"phase": "decoding", "tok_s": 1})
    row = activity.latest_workload()
    assert row is not None
    assert row["kind"] == "gpt_oss"


def test_minimax_fetch_live_parses_list(monkeypatch):
    from monitor import minimax

    minimax.reset_cache()
    monkeypatch.setenv("MINIMAX_URL", "http://127.0.0.1:20000")

    def fake_get(path: str, timeout: float = 0.4):
        if path == "/v1/videos/generations":
            return "ok", {
                "object": "list",
                "data": [
                    {
                        "id": "vid_done",
                        "status": "completed",
                        "progress": 1.0,
                        "started_at": 1,
                    },
                    {
                        "id": "vid_run",
                        "status": "running",
                        "phase": "denoising",
                        "progress": 0.42,
                        "step": 3,
                        "total_steps": 8,
                        "started_at": 99,
                        "request": {"mode": "fl2va"},
                    },
                ],
            }
        if path == "/v1/health":
            return "ok", {"model": "MiniMaxAI/MiniMax-H3"}
        return "error", None

    monkeypatch.setattr(minimax, "_get_json", fake_get)
    row = minimax.fetch_live()
    assert row is not None
    assert row["kind"] == "video"
    assert row["model"] == "MiniMax-H3"
    assert row["progress"] == 0.42
    assert row["mode"] == "fl2va"
    assert row["job_id"] == "vid_run"


def test_minimax_negative_cache_after_404(monkeypatch):
    from monitor import minimax

    minimax.reset_cache()
    monkeypatch.setenv("MINIMAX_URL", "http://127.0.0.1:20000")
    calls = {"n": 0}

    def fake_get(path: str, timeout: float = 0.4):
        calls["n"] += 1
        if path == "/v1/videos/generations":
            return "404", None
        return "error", None

    monkeypatch.setattr(minimax, "_get_json", fake_get)
    monkeypatch.setattr(minimax.time, "time", lambda: 1000.0)
    assert minimax.fetch_live() is None
    assert calls["n"] == 1
    # Same frame cache + negative cache: no more HTTP.
    assert minimax.fetch_live() is None
    assert calls["n"] == 1
    # After frame TTL, still negative-cached.
    monkeypatch.setattr(minimax.time, "time", lambda: 1001.0)
    assert minimax.fetch_live() is None
    assert calls["n"] == 1


def test_minimax_skips_without_expectation(monkeypatch):
    from monitor import minimax

    minimax.reset_cache()
    monkeypatch.delenv("MINIMAX_URL", raising=False)
    calls = {"n": 0}
    now = {"t": 5000.0}

    def fake_get(path: str, timeout: float = 0.4):
        calls["n"] += 1
        if path == "/v1/models":
            return "ok", {"data": [{"id": "openai/gpt-oss-20b"}]}
        raise AssertionError(f"unexpected probe {path}")

    monkeypatch.setattr(minimax, "_get_json", fake_get)
    monkeypatch.setattr(minimax.time, "time", lambda: now["t"])
    assert minimax.fetch_live() is None
    assert calls["n"] == 1  # models check only
    # Past frame TTL, expectation still cached → no more HTTP.
    now["t"] = 5001.0
    assert minimax.fetch_live() is None
    assert calls["n"] == 1


def test_workload_and_chart_share_one_minimax_fetch(monkeypatch):
    from monitor import minimax

    minimax.reset_cache()
    activity._WORKLOAD_FRAME.update({"at": 0.0, "max_age_s": None, "row": None})
    calls = {"n": 0}

    def fake_live():
        calls["n"] += 1
        return {
            "phase": "denoising",
            "kind": "video",
            "model": "MiniMax-H3",
            "progress": 0.5,
            "step": 4,
            "total_steps": 8,
        }

    monkeypatch.setattr(minimax, "fetch_live", fake_live)
    monkeypatch.setattr("monitor.gpt_oss.fetch_live", lambda: None)
    monkeypatch.setattr(activity, "latest", lambda max_age_s=120.0: None)
    w1 = activity.latest_workload()
    chart = activity.latest_chart()
    assert w1 is not None
    assert chart is not None
    assert chart["mode"] == "video"
    assert calls["n"] == 1


def test_term_render_frame_video():
    from monitor import term

    hist = term.new_history(n=8)
    snap = {
        "card_type": "p150a",
        "architecture": "Blackhole · Tensix",
        "fw_bundle": "18.10.0.0",
        "pcie": "32.0 GT/s x16",
        "kmd": "2.11.0",
        "device_present": True,
        "temp_c": 70.0,
        "power_w": 120.0,
        "aiclk_mhz": 1350.0,
        "ram_used_gib": 8.0,
        "ram_total_gib": 30.0,
    }
    chart = {
        "mode": "video",
        "value": 42.0,
        "model": "MiniMax-H3",
        "step": 3,
        "total_steps": 8,
    }
    frame = term.render_frame(snap, "Denoising  ·  MiniMax-H3  ·  42%", chart, hist)
    assert "TensCUDA Monitor" in frame
    assert "Gen progress" in frame
    assert "42%" in frame
    assert "Temperature" in frame
    assert "Host RAM" in frame
    assert "╭" in frame and "╰" in frame
    assert "\033[" not in frame

    colored = term.render_frame(
        snap, "Denoising  ·  MiniMax-H3  ·  42%", chart, term.new_history(n=8), color=True
    )
    assert "\033[38;2;" in colored
    assert "Gen progress" in colored
    assert "READY" in colored


def test_main_dispatches_tty(monkeypatch):
    import monitor.__main__ as entry
    import monitor.term as term_mod

    called = {}

    def fake_term(argv):
        called["argv"] = list(argv)
        return 42

    monkeypatch.setattr(term_mod, "main", fake_term)
    assert entry._wants_tty(["monitor", "--tty"])
    assert entry._wants_tty(["monitor", "tty", "--interval", "2"])
    assert not entry._wants_tty(["monitor"])
    assert entry.main(["monitor", "--tty", "--interval", "2"]) == 42
    assert called["argv"] == ["--interval", "2"]
