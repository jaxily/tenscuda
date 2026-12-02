#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Jake Johnson / UpTens
# SPDX-License-Identifier: Apache-2.0
"""Bottleneck trace for gpt-oss-20b fused_b1 on 1xP150 (run *inside* the fast image).

Times traced dense + routed-expert streams, paged SDPA decode vs position/k_chunk,
and LM-head stream vs readers. Writes JSON with estimated decode budget + cache notes.

  export GPTOSS_TT_CONFIG='{"trace_region_size":786432000,"trace_mode":"all"}'
  export MESH_DEVICE=P150 TT_METAL_VISIBLE_DEVICES=0
  export GPT_OSS_20B_FUSED_B1=1 GPT_OSS_20B_TP1_ND_EXPERTS=balanced
  python3 /scripts/gpt_oss_fused_b1_bottleneck_trace.py --out /results/bottleneck.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import ttnn

# Image path: /opt/tt-metal/...
sys.path.insert(0, "/opt/tt-metal")

from models.autoports.openai_gpt_oss_20b.tt.fused_b1.check_ops import (  # noqa: E402
    flat_input,
    open_mesh,
    zeros_flat,
)
from models.autoports.openai_gpt_oss_20b.tt.fused_b1.config import (  # noqa: E402
    LM_HEAD_DECODE_WEIGHT_DTYPE,
    LM_HEAD_STREAM_PREFETCH,
    expert_decode_weight_dtype,
)
from models.autoports.openai_gpt_oss_20b.tt.fused_b1.stream import (  # noqa: E402
    ExpertDownStream,
    ExpertGateUpStream,
    LinearStream,
    as_stream_tensor,
    linear_stream_rows,
    stream_down_layout,
    stream_gate_up_layout,
    stream_linear_layout,
)
from models.autoports.openai_gpt_oss_20b.tt.fused_b1.boundary import DecodeBoundary  # noqa: E402
from models.autoports.openai_gpt_oss_20b.tt.fused_b1.terminal import DecodeTerminal  # noqa: E402


H, QH, KVH, HD, TILE = 2880, 64, 8, 64, 32
E, I, I_PAD, TOP_K = 32, 720, 768, 4
N_LAYERS = 24
N_SLIDING = 12  # alternating sliding/full in gpt-oss-20b
N_FULL = 12
BLOCK = 64
SDPA_SCALE = 1.0 / 8.0


def timed_trace(mesh, fn, reps: int) -> float:
    """Warm + capture device trace; return median µs/call over 7 execute samples."""
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    samples = []
    for _ in range(7):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - t0) / reps)
    ttnn.release_trace(mesh, tid)
    return sorted(samples)[3] * 1e6


def timed_sync(mesh, fn, reps: int) -> float:
    """Host wall median for ops that allocate inside the call (SDPA decode)."""
    for _ in range(3):
        fn()
    ttnn.synchronize_device(mesh)
    samples = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - t0) / reps)
    return sorted(samples)[3] * 1e6


def heads_tensor(mesh, n, core):
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(core, core)}),
            (-(-n // TILE) * TILE, HD),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(
        torch.zeros(1, 1, n, HD),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _parse_ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v.strip()]


def run_streams(mesh, report, args, wdt):
    banks = mesh.dram_grid_size().x
    nq = (QH + 2 * KVH) * HD
    wq, bq = torch.randn(H, nq) * 0.02, torch.randn(nq) * 0.5
    wo, bo = torch.randn(QH * HD, H) * 0.02, torch.randn(H) * 0.5
    w_qkv = as_stream_tensor(
        mesh, [stream_linear_layout(wq, bq, banks)], linear_stream_rows(mesh, H, nq), ttnn.bfloat8_b, None
    )
    w_o = as_stream_tensor(
        mesh, [stream_linear_layout(wo, bo, banks)], linear_stream_rows(mesh, QH * HD, H), ttnn.bfloat8_b, None
    )
    x = torch.randn(H)
    x_dev = flat_input(mesh, [x], H)
    q = heads_tensor(mesh, QH, ttnn.CoreCoord(0, 0))
    k = heads_tensor(mesh, KVH, ttnn.CoreCoord(1, 0))
    v = heads_tensor(mesh, KVH, ttnn.CoreCoord(0, 0))
    attn = torch.randn(1, 1, QH, HD)
    attn_dev = ttnn.from_torch(
        attn,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    out = zeros_flat(mesh, H)
    qkv_bytes = linear_stream_rows(mesh, H, nq) * banks * TILE * 1088 / 1024
    o_bytes = linear_stream_rows(mesh, QH * HD, H) * banks * TILE * 1088 / 1024

    for r in _parse_ints(args.qkv_readers):
        op = LinearStream(
            mesh, H // TILE, nq, ttnn.bfloat8_b, readers=r, out_mode=3, heads=(QH * HD // TILE, KVH * HD // TILE)
        )
        us = timed_trace(mesh, lambda op=op: op(x_dev, w_qkv, (q, k, v)), args.reps)
        row = {"op": "qkv", "readers": r, "us": us, "gbs": qkv_bytes / us / 1e3}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)

    for r in _parse_ints(args.o_readers):
        op = LinearStream(mesh, QH * HD // TILE, H, ttnn.bfloat8_b, readers=r, x_pages=HD // TILE, out_mode=5)
        us = timed_trace(mesh, lambda op=op: op(attn_dev, w_o, out), args.reps)
        row = {"op": "o_proj", "readers": r, "us": us, "gbs": o_bytes / us / 1e3}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)

    g = torch.Generator().manual_seed(1)
    gate = torch.randn(E, H, I_PAD, generator=g) * 0.03
    up = torch.randn(E, H, I_PAD, generator=g) * 0.03
    gate[..., I:] = 0
    up[..., I:] = 0
    gb = torch.randn(E, I_PAD, generator=g) * 0.5
    ub = torch.randn(E, I_PAD, generator=g) * 0.5
    gb[..., I:] = 0
    ub[..., I:] = 0
    down = torch.randn(E, I_PAD, H, generator=g) * 0.03
    down[:, I:] = 0
    db = torch.randn(E, H, generator=g) * 0.5
    gu_layouts = [stream_gate_up_layout(torch.cat([gate, up], -1), torch.cat([gb, ub], -1), banks)]
    dn_layouts = [stream_down_layout(down, db, banks)]
    ids = [3, 17, 0, 31]
    scores = torch.softmax(torch.randn(TOP_K, generator=g), 0)
    ids_tt = ttnn.from_torch(
        torch.tensor([ids + [0] * 28], dtype=torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    sc_tt = ttnn.from_torch(
        torch.cat([scores, torch.zeros(28)]).reshape(1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    act = ttnn.from_torch(
        torch.zeros(TOP_K, I_PAD),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    x_e = flat_input(mesh, [torch.randn(H)], H)
    out_e = zeros_flat(mesh, H)

    gu_probe = ExpertGateUpStream(mesh, H, I_PAD, TOP_K, 7.0, 1.702, readers=3, weight_dtype=wdt)
    dn_probe = ExpertDownStream(mesh, H, I_PAD, TOP_K, readers=2, weight_dtype=wdt)
    gu_tt = as_stream_tensor(mesh, gu_layouts, gu_probe.weight_rows(E), wdt, None)
    dn_tt = as_stream_tensor(mesh, dn_layouts, dn_probe.weight_rows(E), wdt, None)

    for r in _parse_ints(args.gate_up_readers):
        try:
            op = ExpertGateUpStream(mesh, H, I_PAD, TOP_K, 7.0, 1.702, readers=r, weight_dtype=wdt)
            us = timed_trace(mesh, lambda op=op: op(x_e, ids_tt, sc_tt, gu_tt, act), args.reps)
            row = {
                "op": "expert_gate_up",
                "readers": r,
                "us": us,
                "packet_bytes": getattr(op, "page_bytes", None),
            }
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "expert_gate_up", "readers": r, "error": str(exc)[:240]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)

    for r in _parse_ints(args.down_readers):
        try:
            gu = ExpertGateUpStream(mesh, H, I_PAD, TOP_K, 7.0, 1.702, readers=3, weight_dtype=wdt)
            gu(x_e, ids_tt, sc_tt, gu_tt, act)
            ttnn.synchronize_device(mesh)
            op = ExpertDownStream(mesh, H, I_PAD, TOP_K, readers=r, weight_dtype=wdt)
            us = timed_trace(mesh, lambda op=op: op(act, ids_tt, sc_tt, dn_tt, out_e), args.reps)
            row = {
                "op": "expert_down",
                "readers": r,
                "us": us,
                "packet_bytes": getattr(op, "packet_bytes", None),
                "full_packets": getattr(op, "full_packets", None),
                "tail_bytes": getattr(op, "tail_bytes", None),
            }
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "expert_down", "readers": r, "error": str(exc)[:240]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)


def run_sdpa(mesh, report, args):
    """Paged SDPA decode vs position + k_chunk (sliding vs full). Sync-timed (allocating op)."""
    rep = ttnn.ReplicateTensorToMesh(mesh)
    positions = _parse_ints(args.sdpa_positions)
    chunks = _parse_ints(args.sdpa_k_chunks)
    maxp = max(positions) + 1
    blocks = -(-maxp // BLOCK)
    torch.manual_seed(2)
    k = torch.randn(blocks, KVH, BLOCK, HD)
    v = torch.randn(blocks, KVH, BLOCK, HD)
    kc = ttnn.from_torch(k, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    vc = ttnn.from_torch(v, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    table = ttnn.from_torch(
        torch.arange(blocks, dtype=torch.int32).reshape(1, -1),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=rep,
    )
    q = ttnn.from_torch(
        torch.randn(1, 1, QH, HD),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=rep,
    )
    cc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    grid = (8, 8)
    reps = max(8, args.reps // 4)

    for sliding, window in ((True, 128), (False, None)):
        for pos in positions:
            pos_t = ttnn.from_torch(
                torch.tensor([pos], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=rep,
            )
            for kc_sz in chunks:
                # Sliding layers: stock default 128; full: 256. Still sweep both.
                try:
                    pc = ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
                        q_chunk_size=0,
                        k_chunk_size=kc_sz,
                        exp_approx_mode=False,
                    )

                    def once(pc=pc, pos_t=pos_t, window=window):
                        out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                            q,
                            kc,
                            vc,
                            cur_pos_tensor=pos_t,
                            page_table_tensor=table,
                            scale=SDPA_SCALE,
                            program_config=pc,
                            compute_kernel_config=cc,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            **({"sliding_window_size": window} if window is not None else {}),
                        )
                        out.deallocate(True)

                    us = timed_sync(mesh, once, reps)
                    row = {
                        "op": "sdpa_sliding" if sliding else "sdpa_full",
                        "pos": pos,
                        "k_chunk": kc_sz,
                        "grid": list(grid),
                        "us": us,
                        "method": "sync",
                        "default_chunk": (128 if sliding else 256),
                    }
                    report["timing"].append(row)
                    print(json.dumps(row), flush=True)
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "op": "sdpa_sliding" if sliding else "sdpa_full",
                        "pos": pos,
                        "k_chunk": kc_sz,
                        "error": str(exc)[:300],
                    }
                    report["timing"].append(row)
                    print(json.dumps(row), flush=True)
            pos_t.deallocate(True)


def _hf_snapshot_config():
    snap = os.environ.get(
        "GPT_OSS_20B_SNAPSHOT",
        "/hf/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee",
    )
    cfg_path = Path(f"{snap}/config.json")
    if not cfg_path.is_file():
        # Offline harness container may lack HF mount; gpt-oss-20b TP1 shapes are fixed.
        return SimpleNamespace(
            hidden_size=H,
            head_dim=HD,
            num_attention_heads=QH,
            num_key_value_heads=KVH,
            max_position_embeddings=131072,
            rope_theta=150000.0,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 32.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 4096,
            },
            vocab_size=201088,
            rms_norm_eps=1e-5,
        )
    cfg = json.loads(cfg_path.read_text())
    return SimpleNamespace(
        hidden_size=int(cfg["hidden_size"]),
        head_dim=int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]),
        num_attention_heads=int(cfg["num_attention_heads"]),
        num_key_value_heads=int(cfg["num_key_value_heads"]),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 131072)),
        rope_theta=float(cfg.get("rope_theta", 150000.0)),
        rope_scaling=cfg.get("rope_scaling"),
        vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
    )


def run_rope_kv_lm_pick(mesh, report, args):
    """Fused QK RoPE, paged KV update (fused vs split), LM pick after full-vocab head."""
    from models.tt_transformers.tt.common import rope_scaling_model_factory
    from models.tt_transformers.tt.rope import RotarySetup

    rep = ttnn.ReplicateTensorToMesh(mesh)
    hf = _hf_snapshot_config()
    torch.manual_seed(5)
    rope = RotarySetup(
        device=mesh,
        batch_size=1,
        head_dim=hf.head_dim,
        max_seq_len=hf.max_position_embeddings,
        rope_theta=hf.rope_theta,
        rope_scaling=rope_scaling_model_factory(hf.rope_scaling),
        use_qk_fused=True,
        datatype=ttnn.bfloat16,
        shard_batch_to_mesh_dim=0,
    )
    trans = rope.get_both_trans_mats()["decode"]

    def pad32(n: int) -> int:
        return -(-n // TILE) * TILE

    q_shape = ttnn.Shape([1, 1, QH, HD])
    q_pad = ttnn.Shape([1, 1, pad32(QH), HD])
    k_shape = ttnn.Shape([1, 1, KVH, HD])
    k_pad = ttnn.Shape([1, 1, pad32(KVH), HD])

    tt_q = heads_tensor(mesh, QH, ttnn.CoreCoord(0, 0))
    tt_k = heads_tensor(mesh, KVH, ttnn.CoreCoord(1, 0))
    tt_v = heads_tensor(mesh, KVH, ttnn.CoreCoord(0, 0))

    for pos in _parse_ints(args.rope_positions):
        rot_idxs = torch.tensor([pos], dtype=torch.int32)
        cos, sin = rope.get_rot_mats(rot_idxs)

        def rope_at(cos=cos, sin=sin):
            tq, tk = ttnn.experimental.rotary_embedding_llama_fused_qk(tt_q, tt_k, cos, sin, trans)
            tq = ttnn.reshape(tq, q_shape, q_pad)
            tk = ttnn.reshape(tk, k_shape, k_pad)
            tq.deallocate(True)
            tk.deallocate(True)

        try:
            # Time only fused QK rotary (cos/sin precomputed like DecodeInputs after warmup).
            us = timed_sync(mesh, rope_at, max(8, args.reps // 4))
            row = {"op": "rope_fused_qk", "pos": pos, "us": us, "method": "sync"}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "rope_fused_qk", "pos": pos, "error": str(exc)[:300]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)

    # Paged KV caches (BFP8, same family as live SDPA trace).
    num_blocks = max(32, max(_parse_ints(args.kv_positions)) // BLOCK + 2)
    kv_shape = torch.zeros(num_blocks, KVH, BLOCK, HD)
    k_cache = ttnn.from_torch(
        kv_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
    )
    v_cache = ttnn.from_torch(
        kv_shape.clone(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
    )
    table = ttnn.from_torch(
        torch.arange(num_blocks, dtype=torch.int32).reshape(1, -1),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=rep,
    )
    reps = max(8, args.reps // 4)

    for pos in _parse_ints(args.kv_positions):
        pos_t = ttnn.from_torch(
            torch.tensor([pos], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )

        def kv_fused(pos_t=pos_t):
            ttnn.experimental.paged_fused_update_cache(
                k_cache, tt_k, v_cache, tt_v, update_idxs_tensor=pos_t, page_table=table
            )

        try:
            us = timed_sync(mesh, kv_fused, reps)
            row = {"op": "kv_fused_update", "pos": pos, "us": us, "method": "sync", "path": "full_attention_layers"}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "kv_fused_update", "pos": pos, "error": str(exc)[:300]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)

        def kv_split(pos_t=pos_t):
            # Sliding-window path keeps K/V in head-sharded L1 (decoder does not DRAM-stage here).
            ttnn.experimental.paged_update_cache(k_cache, tt_k, update_idxs_tensor=pos_t, page_table=table)
            ttnn.experimental.paged_update_cache(v_cache, tt_v, update_idxs_tensor=pos_t, page_table=table)

        try:
            us = timed_sync(mesh, kv_split, reps)
            row = {"op": "kv_split_update", "pos": pos, "us": us, "method": "sync", "path": "sliding_window_layers"}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "kv_split_update", "pos": pos, "error": str(exc)[:300]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        pos_t.deallocate(True)

    V = hf.vocab_size
    W = torch.randn(V, H) * 0.02
    term = DecodeTerminal(mesh, hf, W, None)
    x_dev = flat_input(mesh, [torch.randn(H)], H)
    term.lm_head(x_dev, sampling=False)
    ttnn.synchronize_device(mesh)
    values, ids = term.gathered_values, term.gathered_ids
    tok = term.new_token_tensor()

    def pick_fn():
        term.pick(values, ids, tok)

    try:
        us = timed_sync(mesh, pick_fn, max(8, args.reps // 4))
        row = {"op": "lm_pick", "vocab": V, "us": us, "method": "sync", "path": "terminal_pick.split_argmax"}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)
    except Exception as exc:  # noqa: BLE001
        row = {"op": "lm_pick", "error": str(exc)[:300]}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)


def run_boundary_router(mesh, report, args):
    """TP1 DecodeBoundary (residual+RMSNorm, no fabric) + router LinearStream out_mode=4."""
    eps = 1e-5
    torch.manual_seed(4)
    bnd = DecodeBoundary(mesh, H, eps, 1)
    residual = flat_input(mesh, [torch.randn(H)], H)
    partial = flat_input(mesh, [torch.randn(H)], H)
    flat = torch.zeros(1, 1, 1, bnd.tiles * 32 * 32)
    flat[..., :H] = torch.rand(H) + 0.5
    gamma = ttnn.from_torch(
        flat,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    try:
        us = timed_trace(
            mesh,
            lambda: bnd(residual, gamma, partial=partial, site="attn"),
            max(16, args.reps // 2),
        )
        row = {"op": "boundary_tp1", "us": us, "sites_per_layer": 2, "note": "attn site; moe site same cost @ TP1"}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)
    except Exception as exc:  # noqa: BLE001
        row = {"op": "boundary_tp1", "error": str(exc)[:300]}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)

    # Router: [H, E] + bias -> top-k ids/scores (out_mode 4).
    banks = mesh.dram_grid_size().x
    rw = torch.randn(H, E) * 0.02
    rb = torch.randn(E) * 0.5
    wr = as_stream_tensor(
        mesh,
        [stream_linear_layout(rw, rb, banks)],
        linear_stream_rows(mesh, H, E),
        ttnn.bfloat8_b,
        None,
    )
    x = flat_input(mesh, [torch.randn(H)], H)
    ids = ttnn.from_torch(
        torch.zeros(1, 32, dtype=torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    scores = ttnn.from_torch(
        torch.zeros(1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    try:
        op = LinearStream(
            mesh,
            H // TILE,
            E,
            ttnn.bfloat8_b,
            readers=1,
            out_mode=4,
            out_page_bytes=64,
            heads=(TOP_K, E),
        )
        us = timed_trace(mesh, lambda: op(x, wr, (ids, scores)), max(16, args.reps // 2))
        row = {"op": "router", "readers": 1, "experts": E, "top_k": TOP_K, "us": us}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)
    except Exception as exc:  # noqa: BLE001
        row = {"op": "router", "error": str(exc)[:300]}
        report["timing"].append(row)
        print(json.dumps(row), flush=True)


def run_lm_head(mesh, report, args):
    """LM-head DecodeTerminal stream vs readers (reduced vocab for sweep + optional full vocab)."""
    banks = mesh.dram_grid_size().x
    torch.manual_seed(3)
    x = torch.randn(H)
    x_dev = flat_input(mesh, [x], H)

    for V in _parse_ints(args.lm_vocabs):
        W = torch.randn(V, H) * 0.02
        # One terminal at default readers for end-to-end folded+candidates cost.
        term0 = DecodeTerminal(mesh, SimpleNamespace(vocab_size=V, hidden_size=H), W, None)
        try:
            us = timed_trace(mesh, lambda t=term0: t.lm_head(x_dev, sampling=False), max(8, args.reps // 2))
            row = {
                "op": "lm_head",
                "vocab": V,
                "readers": 1,  # config LM_HEAD_STREAM_READERS default
                "prefetch": LM_HEAD_STREAM_PREFETCH,
                "us": us,
                "path": "DecodeTerminal.lm_head",
            }
            report["timing"].append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"op": "lm_head", "vocab": V, "readers": 1, "error": str(exc)[:300]}
            report["timing"].append(row)
            print(json.dumps(row), flush=True)

        # Reader sweep on the raw LinearStream (same shapes as terminal, no exchange).
        vd = -(-V // TILE) * TILE
        n_tiles = vd // TILE
        row_tiles = -(-n_tiles // TILE)
        layouts = []
        wd = torch.zeros(H, vd)
        wd[:, :V] = W.transpose(0, 1)[:, :V] if V <= vd else W.transpose(0, 1)
        bias = torch.zeros(vd)
        if V < vd:
            bias[V:] = -1.0e30
        layouts.append(stream_linear_layout(wd, bias, banks))
        rows = linear_stream_rows(mesh, H, vd)
        weights = as_stream_tensor(mesh, layouts, rows, LM_HEAD_DECODE_WEIGHT_DTYPE, None)
        folded = ttnn.from_torch(
            torch.full((1, 1, TILE, 1 << (row_tiles * TILE - 1).bit_length()), -1.0e30),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        prefetches = _parse_ints(args.lm_prefetch) if getattr(args, "lm_prefetch", "") else [LM_HEAD_STREAM_PREFETCH]
        for r in _parse_ints(args.lm_readers):
            for pref in prefetches:
                try:
                    op = LinearStream(
                        mesh,
                        H // TILE,
                        vd,
                        LM_HEAD_DECODE_WEIGHT_DTYPE,
                        readers=r,
                        heads=(n_tiles, 0),
                        head_tiles=row_tiles,
                        prefetch_cols=pref,
                    )
                    us = timed_trace(
                        mesh,
                        lambda op=op: op(x_dev, weights, (folded, folded, folded)),
                        max(8, args.reps // 2),
                    )
                    row = {
                        "op": "lm_head_stream",
                        "vocab": V,
                        "vd": vd,
                        "readers": r,
                        "prefetch": pref,
                        "us": us,
                        "path": "LinearStream",
                    }
                    report["timing"].append(row)
                    print(json.dumps(row), flush=True)
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "op": "lm_head_stream",
                        "vocab": V,
                        "readers": r,
                        "prefetch": pref,
                        "error": str(exc)[:300],
                    }
                    report["timing"].append(row)
                    print(json.dumps(row), flush=True)


def summarize(report):
    by_op: dict[str, list] = {}
    for row in report["timing"]:
        if "us" in row:
            key = row["op"]
            # Keep SDPA rows distinct by (op, pos, k_chunk) in timing; best picks min us per op name.
            by_op.setdefault(key, []).append(row)

    best = {}
    for op, rows in by_op.items():
        best[op] = min(rows, key=lambda r: r["us"])
    report["best"] = best

    stream_ops = ("qkv", "o_proj", "expert_gate_up", "expert_down")
    layer_us = sum(best[o]["us"] for o in stream_ops if o in best)
    report["est_layer_stream_us"] = layer_us if layer_us else None
    report["est_tok_s_if_stream_only_24L"] = 1e6 / (layer_us * N_LAYERS) if layer_us else None

    # Prefer mid-context defaults: sliding@128 / full@2048 with stock k_chunk.
    def pick_sdpa(op_name, prefer_pos, default_chunk):
        rows = [r for r in by_op.get(op_name, []) if r.get("k_chunk") == default_chunk]
        if not rows:
            rows = by_op.get(op_name, [])
        if not rows:
            return None
        exact = [r for r in rows if r.get("pos") == prefer_pos]
        return min(exact or rows, key=lambda r: abs(r.get("pos", 0) - prefer_pos))

    sdpa_s = pick_sdpa("sdpa_sliding", 128, 128)
    sdpa_f = pick_sdpa("sdpa_full", 2048, 256)
    # Prefer full-vocab DecodeTerminal timing when present.
    lm_rows = [r for r in report["timing"] if r.get("op") == "lm_head" and "us" in r]
    if lm_rows:
        full = [r for r in lm_rows if r.get("vocab") == 201088]
        lm = min(full or lm_rows, key=lambda r: r["us"])
    else:
        lm = best.get("lm_head_stream")
    boundary = best.get("boundary_tp1")
    router = best.get("router")
    rope = best.get("rope_fused_qk")
    kv_fused = best.get("kv_fused_update")
    kv_split = best.get("kv_split_update")
    lm_pick = best.get("lm_pick")
    lm_stream_full = next(
        (r for r in report["timing"] if r.get("op") == "lm_head_stream" and r.get("vocab") == 201088 and "us" in r),
        None,
    )

    attn_us = 0.0
    if sdpa_s:
        attn_us += sdpa_s["us"] * N_SLIDING
    if sdpa_f:
        attn_us += sdpa_f["us"] * N_FULL
    lm_us = lm["us"] if lm else 0.0
    # 24 layers × 2 sites (attn + moe)
    boundary_us = (boundary["us"] * N_LAYERS * 2) if boundary else 0.0
    router_us = (router["us"] * N_LAYERS) if router else 0.0
    rope_us = (rope["us"] * N_LAYERS) if rope else 0.0
    kv_us = 0.0
    if kv_fused:
        kv_us += kv_fused["us"] * N_FULL
    if kv_split:
        kv_us += kv_split["us"] * N_SLIDING
    lm_pick_us = lm_pick["us"] if lm_pick else 0.0
    lm_exchange_est = None
    if lm and lm_stream_full:
        lm_exchange_est = max(0.0, lm["us"] - lm_stream_full["us"] - lm_pick_us)
    stream_tok_us = (layer_us * N_LAYERS) if layer_us else 0.0
    accounted = stream_tok_us + attn_us + lm_us + boundary_us + router_us + rope_us + kv_us + lm_pick_us
    if lm_exchange_est:
        accounted += lm_exchange_est
    live_fused_us = 1e6 / 97.0  # ~97 tok/s reference
    report["budget"] = {
        "stream_24L_us": stream_tok_us or None,
        "sdpa_12s_12f_us": attn_us or None,
        "lm_head_us": lm_us or None,
        "boundary_48_us": boundary_us or None,
        "router_24_us": router_us or None,
        "rope_24_us": rope_us or None,
        "kv_12f_12s_us": kv_us or None,
        "lm_pick_us": lm_pick_us or None,
        "lm_exchange_est_us": lm_exchange_est,
        "accounted_us": accounted or None,
        "live_fused_us_at_97tok": live_fused_us,
        "accounted_share_of_live": (accounted / live_fused_us) if accounted else None,
        "unaccounted_us": (live_fused_us - accounted) if accounted else None,
        "sdpa_sliding_ref": sdpa_s,
        "sdpa_full_ref": sdpa_f,
        "lm_ref": lm,
        "boundary_ref": boundary,
        "router_ref": router,
        "rope_ref": rope,
        "kv_fused_ref": kv_fused,
        "kv_split_ref": kv_split,
        "lm_pick_ref": lm_pick,
    }

    report["bottlenecks"] = []
    pieces = []
    if layer_us:
        for o in stream_ops:
            if o in best:
                pieces.append((o, best[o]["us"] * N_LAYERS, best[o]))
    if sdpa_s:
        pieces.append(("sdpa_sliding_x12", sdpa_s["us"] * N_SLIDING, sdpa_s))
    if sdpa_f:
        pieces.append(("sdpa_full_x12", sdpa_f["us"] * N_FULL, sdpa_f))
    if lm:
        pieces.append(("lm_head_x1", lm["us"], lm))
    if boundary:
        pieces.append(("boundary_x48", boundary_us, boundary))
    if router:
        pieces.append(("router_x24", router_us, router))
    if rope:
        pieces.append(("rope_x24", rope_us, rope))
    if kv_fused:
        pieces.append(("kv_fused_x12", kv_fused["us"] * N_FULL, kv_fused))
    if kv_split:
        pieces.append(("kv_split_x12", kv_split["us"] * N_SLIDING, kv_split))
    if lm_pick:
        pieces.append(("lm_pick_x1", lm_pick_us, lm_pick))
    if lm_exchange_est and lm_exchange_est > 0:
        pieces.append(("lm_exchange_est_x1", lm_exchange_est, {"us": lm_exchange_est}))
    pieces.sort(key=lambda x: -x[1])
    for name, us, meta in pieces:
        report["bottlenecks"].append(
            {
                "op": name,
                "best_us_tok": us,
                "share_of_accounted": (us / accounted) if accounted else None,
                "meta": {k: meta[k] for k in meta if k in ("readers", "pos", "k_chunk", "vocab", "us")},
            }
        )

    defaults = {
        "qkv": 2,
        "o_proj": 2,
        "expert_gate_up": 3,
        "expert_down": 2,
        "lm_head_stream": 1,
    }
    for op, row in best.items():
        d = defaults.get(op)
        if d is None:
            continue
        default_row = next((r for r in by_op[op] if r.get("readers") == d and "us" in r), None)
        if default_row and row.get("readers") != d and row["us"] + 0.5 < default_row["us"]:
            report["fix_candidates"].append(
                {
                    "op": op,
                    "from_readers": d,
                    "to_readers": row["readers"],
                    "from_us": default_row["us"],
                    "to_us": row["us"],
                    "delta_us": default_row["us"] - row["us"],
                    "delta_pct": 100.0 * (default_row["us"] - row["us"]) / default_row["us"],
                }
            )

    # SDPA k_chunk wins vs stock default at same pos
    for op_name, default_chunk in (("sdpa_sliding", 128), ("sdpa_full", 256)):
        by_pos: dict[int, list] = {}
        for r in by_op.get(op_name, []):
            by_pos.setdefault(r["pos"], []).append(r)
        for pos, rows in by_pos.items():
            stock = next((r for r in rows if r.get("k_chunk") == default_chunk and "us" in r), None)
            if not stock:
                continue
            winner = min((r for r in rows if "us" in r), key=lambda r: r["us"])
            if winner["k_chunk"] != default_chunk and winner["us"] + 0.5 < stock["us"]:
                report["fix_candidates"].append(
                    {
                        "op": op_name,
                        "pos": pos,
                        "from_k_chunk": default_chunk,
                        "to_k_chunk": winner["k_chunk"],
                        "from_us": stock["us"],
                        "to_us": winner["us"],
                        "delta_us": stock["us"] - winner["us"],
                        "delta_pct": 100.0 * (stock["us"] - winner["us"]) / stock["us"],
                    }
                )

    report["cache_notes"] = [
        "Weight tensorbin cache under TT_CACHE_PATH / TT_METAL_CACHE — keep warm; cold load dominates first serve boot.",
        "Device program/JIT cache is process-local — first decode compile is expensive; fused profile needs ≥5 warmup reqs.",
        "ttnn begin_trace_capture used for streams/LM-head — same family as fused decode serve traces.",
        "SDPA timed with host sync (op allocates); compare relative k_chunk/pos, not absolute vs stream traces.",
        "Prefetch_all on o_proj did not help bandwidth in prior TP1 linear sweep; L1 column ring is the limiter.",
        "Expert GATE_UP/DOWN readers env-tunable via patched config (GPT_OSS_20B_GATE_UP_READERS / DOWN_READERS).",
        "LM_HEAD_STREAM_READERS still hardcoded to 1 in image config — sweep lm_head_stream for a ≥5% win before patching.",
        "KV cache + page tables stay in DRAM across decode; prefix cache is a separate serve-level lever.",
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=48)
    ap.add_argument("--skip-streams", action="store_true")
    ap.add_argument("--skip-sdpa", action="store_true")
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--skip-boundary", action="store_true")
    ap.add_argument("--skip-rope-kv-pick", action="store_true")
    ap.add_argument("--rope-positions", default="128,2048")
    ap.add_argument("--kv-positions", default="128,2048")
    ap.add_argument("--qkv-readers", default="1,2,4")
    ap.add_argument("--o-readers", default="1,2,3")
    ap.add_argument("--gate-up-readers", default="1,2,3,4")
    ap.add_argument("--down-readers", default="1,2,3,4")
    ap.add_argument("--sdpa-positions", default="128,512,2048,4096")
    ap.add_argument("--sdpa-k-chunks", default="64,128,256,512")
    ap.add_argument("--lm-readers", default="1,2,4")
    ap.add_argument("--lm-prefetch", default="")
    ap.add_argument("--lm-vocabs", default="32768")
    ap.add_argument("--expert-dtype", default=os.environ.get("GPT_OSS_20B_FUSED_EXPERT_DTYPE", "bfp8"))
    args = ap.parse_args()

    torch.manual_seed(0)
    mesh = open_mesh()
    banks = mesh.dram_grid_size().x
    wdt = expert_decode_weight_dtype(args.expert_dtype)

    report = {
        "host": "tens",
        "mesh": list(mesh.shape),
        "banks": banks,
        "expert_dtype": args.expert_dtype,
        "reps": args.reps,
        "timing": [],
        "bottlenecks": [],
        "cache_notes": [],
        "fix_candidates": [],
    }

    if not args.skip_streams:
        run_streams(mesh, report, args, wdt)
    if not args.skip_sdpa:
        run_sdpa(mesh, report, args)
    if not args.skip_boundary:
        run_boundary_router(mesh, report, args)
    if not args.skip_lm_head:
        run_lm_head(mesh, report, args)
    if not args.skip_rope_kv_pick:
        run_rope_kv_lm_pick(mesh, report, args)

    summarize(report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "wrote": str(out),
                "best": report.get("best"),
                "budget": report.get("budget"),
                "fix_candidates": report["fix_candidates"],
                "bottlenecks": report["bottlenecks"][:8],
            },
            indent=2,
        ),
        flush=True,
    )

    from vllm_tt_plugin.worker import close_mesh_device

    close_mesh_device(mesh, json.loads(os.environ["GPTOSS_TT_CONFIG"]))


if __name__ == "__main__":
    main()
