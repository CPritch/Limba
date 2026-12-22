#!/usr/bin/env python3
"""Reproducible Cross-Vendor GPU Scaling Benchmark (Vulkan GLSL Compute & CUDA Triton).
SPDX-License-Identifier: MIT OR Apache-2.0

Measures pure optimizer throughput (us/iter and ms/frame for 15 iterations) across
mesh sizes from 1K to 501K vertices while maintaining FULL active L-BFGS history (m = 6).

Every timed 15-iteration frame replays a genuine pre-recorded 100:1 stiffness-jump
SPD quadratic trajectory (G[0..14], U[1..14]) and asserts hist_len == 6 after timing.

Examples:
    python benchmarks/bench_gpu_scaling.py --backend vulkan --all-adapters
    python benchmarks/bench_gpu_scaling.py --backend triton
"""
from __future__ import annotations

import argparse
import math
import os
import pathlib
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("TRITON_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".triton_cache"))

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHADERS = ROOT / "backends" / "shaders"
sys.path.insert(0, str(ROOT))
from backends.triton.limba_torch import LimbaConfig, LimbaTorch

ENTRY_POINTS = [
    "limba_begin_step",
    "limba_k1_prep_curv_reduce",
    "limba_k2_scalar_loop1",
    "limba_k3_curv_whiten",
    "limba_k4_neumann_reduce",
    "limba_k5_scalar_loop2",
    "limba_k6_finish",
]

DEFAULT_SIDES = [32, 72, 115, 224, 317, 708]  # 1K, 5K, 13K, 50K, 100K, 501K
ST_HDR = 128
RED_SIZE = 48


def build_grid_topology(side: int):
    """Build symmetric 4-neighbor CSR adjacency for a side x side grid."""
    n = side * side
    idx = np.arange(n, dtype=np.int64)
    r, c = idx // side, idx % side
    srcs, dsts = [], []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        m = (nr >= 0) & (nr < side) & (nc >= 0) & (nc < side)
        srcs.append(idx[m])
        dsts.append(nr[m] * side + nc[m])
    src = np.concatenate(srcs)
    dst = np.concatenate(dsts)
    order = np.argsort(dst, kind="mergesort")
    neighbors = src[order]
    counts = np.bincount(dst, minlength=n)
    row_ptr = np.concatenate(([0], np.cumsum(counts)))
    pinned = np.zeros(n, dtype=bool)
    pinned[:side] = True
    return n, row_ptr, neighbors, pinned


def eval_grid_quad_torch(x_flat: torch.Tensor, side: int, k_row: torch.Tensor) -> torch.Tensor:
    """Matrix-free 100:1 stiffness-jump SPD grid Laplacian gradient."""
    xg = x_flat.view(side, side, 3)
    gg = 1e-2 * xg
    diff_x = xg[1:] - xg[:-1]
    kx = k_row[:-1]
    gg[:-1] -= kx * diff_x
    gg[1:] += kx * diff_x
    diff_y = xg[:, 1:] - xg[:, :-1]
    gg[:, :-1] -= k_row * diff_y
    gg[:, 1:] += k_row * diff_y
    return gg.reshape(side * side, 3)


def record_active_trajectory_torch(
    side: int, row_ptr: np.ndarray, neighbors: np.ndarray, pinned: np.ndarray,
    iters: int, cfg: LimbaConfig, device: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Run one real 15-iteration quadratic solve to capture genuine (G[it], U[it]) buffers."""
    n = side * side
    dev = torch.device(device)
    k_row = torch.where(torch.arange(side, device=dev) >= side // 2, 100.0, 1.0)[:, None, None]
    torch.manual_seed(42)
    gx = torch.linspace(0, 1, side, device=dev)[:, None].expand(side, side).reshape(-1)
    gy = torch.linspace(0, 1, side, device=dev)[None, :].expand(side, side).reshape(-1)
    x = torch.stack([0.1 * gx**2, 0.1 * torch.sin(math.pi * gy) * gx, 0.05 * gx], dim=-1) + 0.01 * torch.randn(n, 3, device=dev)
    pin_t = torch.from_numpy(pinned).to(dev)
    x[pin_t] = 0.0

    opt = LimbaTorch(
        n,
        torch.from_numpy(row_ptr).to(dev),
        torch.from_numpy(neighbors).to(dev),
        pin_t,
        cfg,
    )
    opt.begin_step()
    g_seq: list[torch.Tensor] = []
    u_seq: list[torch.Tensor | None] = [None]
    for it in range(iters):
        g = eval_grid_quad_torch(x, side, k_row)
        g_seq.append(g.contiguous())
        d = opt.iterate(g, u_seq[it])
        x = x + d
        if it + 1 < iters:
            u_seq.append(d.contiguous())
    assert len(opt.s_hist) == cfg.memory_m, (
        f"Expected full L-BFGS history m={cfg.memory_m} during trajectory capture, got {len(opt.s_hist)}"
    )
    return g_seq, u_seq


def bench_triton(sides: list[int], iters: int) -> None:
    from backends.triton import LimbaTriton

    assert torch.cuda.is_available(), "CUDA required for Triton backend"
    print(f"\n=== Triton CUDA-Graph Scaling on: {torch.cuda.get_device_name(0)} (Active m=6 History) ===")
    cfg = LimbaConfig(max_step=1.0)
    for side in sides:
        n, rp, nb, pin = build_grid_topology(side)
        g_seq, u_seq = record_active_trajectory_torch(side, rp, nb, pin, iters, cfg, "cuda")
        opt = LimbaTriton(
            n,
            torch.from_numpy(rp).cuda(),
            torch.from_numpy(nb).cuda(),
            torch.from_numpy(pin).cuda(),
            cfg,
        )
        out = torch.empty((n, 3), dtype=torch.float32, device="cuda")

        # Warmup JIT + curvature state
        opt.begin_step()
        for it in range(iters):
            opt.iterate(g_seq[it], u_seq[it], out=out)
        torch.cuda.synchronize()
        assert int(opt.st[2].item()) == cfg.memory_m, f"Warmup hist_len={int(opt.st[2].item())} != {cfg.memory_m}"

        # Capture full 15-iter frame in CUDA Graph
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            opt.begin_step()
            for it in range(iters):
                opt.iterate(g_seq[it], u_seq[it], out=out)

        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()

        runs = 40 if n >= 100000 else 100
        samples = []
        for _ in range(5):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(runs):
                graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            samples.append(ev0.elapsed_time(ev1) / runs)

        hist_after = int(opt.st[2].item())
        assert hist_after == cfg.memory_m, f"Post-timing hist_len={hist_after} != {cfg.memory_m}"
        ms_frame = statistics.median(samples)
        us_iter = (ms_frame * 1000.0) / iters
        pct = 100.0 * ms_frame / 16.6667
        print(f"  {n:7d} verts ({side:3d}x{side:<3d}) | {us_iter:7.1f} us/it | {ms_frame:6.3f} ms/frame | {pct:5.2f}% of 60Hz | hist={hist_after}/{cfg.memory_m}")


def find_glslang() -> str:
    found = shutil.which("glslangValidator")
    if found:
        return found
    local_bin = pathlib.Path.home() / ".local" / "bin" / "glslangValidator"
    if local_bin.is_file():
        return str(local_bin)
    raise RuntimeError("glslangValidator not found in PATH or ~/.local/bin")


def bench_vulkan_adapter(adapter, sides: list[int], iters: int) -> None:
    import wgpu

    info = adapter.info
    print(f"\n=== Vulkan GLSL 450 Scaling on: {info['device']} ({info['backend_type']}, Active m=6 History) ===")
    alims = adapter.limits
    req_limits = {}
    for k in ("max-storage-buffer-binding-size", "max-buffer-size"):
        if k in alims:
            req_limits[k] = min(alims[k], 512 * 1024 * 1024)
    device = adapter.request_device_sync(required_limits=req_limits)
    glslang = find_glslang()

    bgl = device.create_bind_group_layout(
        entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 4, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 5, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 6, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 7, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
        ]
    )
    playout = device.create_pipeline_layout(bind_group_layouts=[bgl])

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        pipelines = {}
        for entry in ENTRY_POINTS:
            src = SHADERS / "glsl" / f"{entry}.comp"
            spv = tmp / f"{entry}.spv"
            subprocess.check_call(
                [glslang, "-V", "--target-env", "vulkan1.2", str(src), "-o", str(spv)],
                stdout=subprocess.DEVNULL,
            )
            mod = device.create_shader_module(code=spv.read_bytes())
            pipelines[entry] = device.create_compute_pipeline(
                layout=playout, compute={"module": mod, "entry_point": "main"}
            )

    cfg = LimbaConfig(max_step=1.0)
    traj_dev = "cuda" if torch.cuda.is_available() else "cpu"

    for side in sides:
        n, rp, nb, pin = build_grid_topology(side)
        num_groups = (n + 127) // 128

        # Check storage buffer size limit for st_mem (128 + 79*N floats)
        st_bytes = (ST_HDR + 79 * n) * 4
        max_sb = device.limits.get("max-storage-buffer-binding-size", device.limits.get("max_storage_buffer_binding_size", 128 * 1024 * 1024))
        if st_bytes > max_sb:
            print(f"  {n:7d} verts ({side:3d}x{side:<3d}) | skipped (st_mem={st_bytes/1e6:.1f} MB exceeds adapter limit)")
            continue

        g_seq_t, u_seq_t = record_active_trajectory_torch(side, rp, nb, pin, iters, cfg, traj_dev)
        g_seq_np = [t.detach().cpu().numpy().astype(np.float32) for t in g_seq_t]
        u_seq_np = [
            (np.zeros((n, 3), dtype=np.float32) if u is None else u.detach().cpu().numpy().astype(np.float32))
            for u in u_seq_t
        ]

        params_bytes = struct.pack(
            "<IIffffffffff",
            n, cfg.memory_m, cfg.neumann_w, cfg.c_strain, cfg.eta_up, cfg.eta_down,
            cfg.spike_snap, cfg.lm_damp, cfg.cos_min, cfg.kink_thresh, cfg.max_step, cfg.initial_scale,
        )
        buf_params = device.create_buffer_with_data(data=params_bytes, usage=wgpu.BufferUsage.UNIFORM)
        buf_out = device.create_buffer(size=n * 3 * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

        topo = np.concatenate([rp.astype(np.uint32), nb.astype(np.uint32)])
        buf_topo = device.create_buffer_with_data(data=topo.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        off_deg = (rp[1:] - rp[:-1]).astype(np.float32)
        vert_meta = np.zeros((n, 4), dtype=np.float32)
        vert_meta[:, 0] = 1.0 / (off_deg + 1.0)
        vert_meta[:, 1] = np.where(off_deg > 0.0, 1.0 / np.sqrt(np.maximum(off_deg, 1.0)), 0.0)
        vert_meta[:, 2] = np.where(pin, 0.0, 1.0)
        buf_meta = device.create_buffer_with_data(data=vert_meta.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        st_init = np.zeros(ST_HDR + 79 * n, dtype=np.float32)
        st_init[3] = 1.0 / (1.0 + cfg.neumann_w)
        st_init[ST_HDR : ST_HDR + n] = 1.0
        buf_st = device.create_buffer_with_data(
            data=st_init.tobytes(), usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )

        red_init = np.zeros(RED_SIZE + RED_SIZE * num_groups, dtype=np.float32)
        buf_red = device.create_buffer_with_data(data=red_init.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        # Create per-iteration bind groups pointing to pre-uploaded G[it] and U[it] buffers (zero host upload in loop!)
        iter_bgs = []
        keep_bufs = []
        for it in range(iters):
            bg_g = device.create_buffer_with_data(data=g_seq_np[it].tobytes(), usage=wgpu.BufferUsage.STORAGE)
            bg_u = device.create_buffer_with_data(data=u_seq_np[it].tobytes(), usage=wgpu.BufferUsage.STORAGE)
            keep_bufs.extend((bg_g, bg_u))
            iter_bgs.append(
                device.create_bind_group(
                    layout=bgl,
                    entries=[
                        {"binding": 0, "resource": {"buffer": buf_params}},
                        {"binding": 1, "resource": {"buffer": bg_g}},
                        {"binding": 2, "resource": {"buffer": bg_u}},
                        {"binding": 3, "resource": {"buffer": buf_out}},
                        {"binding": 4, "resource": {"buffer": buf_topo}},
                        {"binding": 5, "resource": {"buffer": buf_meta}},
                        {"binding": 6, "resource": {"buffer": buf_st}},
                        {"binding": 7, "resource": {"buffer": buf_red}},
                    ],
                )
            )

        def submit_batch(n_frames: int) -> None:
            enc = device.create_command_encoder()
            for _ in range(n_frames):
                cp = enc.begin_compute_pass()
                cp.set_bind_group(0, iter_bgs[0])
                cp.set_pipeline(pipelines["limba_begin_step"])
                cp.dispatch_workgroups(1, 1, 1)
                cp.end()
                for it in range(iters):
                    bg = iter_bgs[it]
                    for name, groups in (
                        ("limba_k1_prep_curv_reduce", num_groups),
                        ("limba_k2_scalar_loop1", 1),
                        ("limba_k3_curv_whiten", num_groups),
                        ("limba_k4_neumann_reduce", num_groups),
                        ("limba_k5_scalar_loop2", 1),
                        ("limba_k6_finish", num_groups),
                    ):
                        cp = enc.begin_compute_pass()
                        cp.set_bind_group(0, bg)
                        cp.set_pipeline(pipelines[name])
                        cp.dispatch_workgroups(groups, 1, 1)
                        cp.end()
            device.queue.submit([enc.finish()])
            # Force GPU completion via tiny 16-byte header readback
            _ = device.queue.read_buffer(buf_st, 0, 16)

        # Warmup
        submit_batch(2)
        st_hdr = np.frombuffer(device.queue.read_buffer(buf_st, 0, 16), dtype=np.float32)
        assert int(st_hdr[2]) == cfg.memory_m, f"Warmup hist_len={int(st_hdr[2])} != {cfg.memory_m}"

        batch = 5 if n >= 500000 else (10 if n >= 100000 else 20)
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            submit_batch(batch)
            t1 = time.perf_counter()
            samples.append((t1 - t0) * 1000.0 / batch)

        st_hdr = np.frombuffer(device.queue.read_buffer(buf_st, 0, 16), dtype=np.float32)
        hist_after = int(st_hdr[2])
        assert hist_after == cfg.memory_m, f"Post-timing hist_len={hist_after} != {cfg.memory_m}"
        ms_frame = statistics.median(samples)
        us_iter = (ms_frame * 1000.0) / iters
        pct = 100.0 * ms_frame / 16.6667
        print(f"  {n:7d} verts ({side:3d}x{side:<3d}) | {us_iter:7.1f} us/it | {ms_frame:6.3f} ms/frame | {pct:5.2f}% of 60Hz | hist={hist_after}/{cfg.memory_m}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Limba GPU Scaling Benchmark (Active m=6 History)")
    parser.add_argument("--backend", choices=["vulkan", "triton", "all"], default="all")
    parser.add_argument("--adapter", type=str, default=None, help="Substring filter for Vulkan adapter name")
    parser.add_argument("--all-adapters", action="store_true", help="Benchmark all hardware Vulkan adapters")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIDES, help="Grid side lengths (N = side^2)")
    parser.add_argument("--iters", type=int, default=15, help="Iterations per frame")
    args = parser.parse_args()

    if args.backend in ("triton", "all"):
        bench_triton(args.sizes, args.iters)

    if args.backend in ("vulkan", "all"):
        import wgpu

        adapters = [
            a for a in wgpu.gpu.enumerate_adapters_sync()
            if a.info["backend_type"] == "Vulkan" and a.info["adapter_type"] != "CPU"
        ]
        if args.adapter:
            adapters = [a for a in adapters if args.adapter.lower() in a.info["device"].lower()]
        elif not args.all_adapters and adapters:
            adapters = [adapters[0]]
        if not adapters:
            print("No matching hardware Vulkan adapters found.", file=sys.stderr)
            return 1
        for ad in adapters:
            bench_vulkan_adapter(ad, args.sizes, args.iters)

    return 0


if __name__ == "__main__":
    sys.exit(main())
