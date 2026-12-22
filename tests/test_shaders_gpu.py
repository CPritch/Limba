#!/usr/bin/env python3
"""GPU Execution, Numerical Parity, and Bit-Exact Determinism Test for GLSL 450, HLSL SM 6.0, and WGSL.
SPDX-License-Identifier: MIT OR Apache-2.0

Compiles and executes all 3 compute shader backends directly on the GPU via wgpu (Vulkan):
  - GLSL 450 -> SPIR-V (glslangValidator) -> GPU execution
  - HLSL SM 6.0 -> SPIR-V (Microsoft DXC -spirv) -> GPU execution
  - WGSL -> naga (wgpu-native) -> GPU execution

Verifies for every backend:
  1. Parity vs LimbaTorch on 16x16 100:1 jump quadratic (kappa = 35,325) at memory_m=6 and memory_m=8.
  2. 3-run bit-exact determinism (max_diff == 0.0) on a multi-block 32x32 (1,024 verts = 8 workgroups) mesh.
"""
from __future__ import annotations

import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
import wgpu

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

ST_HDR = 128
RED_SIZE = 48


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    local_bin = pathlib.Path.home() / ".local" / "bin" / name
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    raise RuntimeError(f"Required shader compiler '{name}' not found")


def compile_glsl_modules(device: wgpu.GPUDevice, tmp: pathlib.Path) -> dict[str, tuple[wgpu.GPUShaderModule, str]]:
    glslang = find_tool("glslangValidator")
    mods = {}
    for entry in ENTRY_POINTS:
        src = SHADERS / "glsl" / f"{entry}.comp"
        spv = tmp / f"glsl_{entry}.spv"
        subprocess.check_call(
            [glslang, "-V", "--target-env", "vulkan1.2", str(src), "-o", str(spv)],
            stdout=subprocess.DEVNULL,
        )
        mods[entry] = (device.create_shader_module(code=spv.read_bytes()), "main")
    return mods


def compile_hlsl_modules(device: wgpu.GPUDevice, tmp: pathlib.Path) -> dict[str, tuple[wgpu.GPUShaderModule, str]]:
    dxc = find_tool("dxc")
    hlsl = SHADERS / "hlsl" / "limba.hlsl"
    mods = {}
    for entry in ENTRY_POINTS:
        spv = tmp / f"hlsl_{entry}.spv"
        subprocess.check_call(
            [dxc, "-T", "cs_6_0", "-E", entry, "-spirv", "-fspv-target-env=vulkan1.2", str(hlsl), "-Fo", str(spv)],
            stdout=subprocess.DEVNULL,
        )
        mods[entry] = (device.create_shader_module(code=spv.read_bytes()), entry)
    return mods


def compile_wgsl_modules(device: wgpu.GPUDevice) -> dict[str, tuple[wgpu.GPUShaderModule, str]]:
    src = (SHADERS / "wgsl" / "limba.wgsl").read_text()
    sm = device.create_shader_module(code=src)
    return {entry: (sm, entry) for entry in ENTRY_POINTS}


class ShaderLimbaRunner:
    """Runs the 7-kernel Limba compute shader pipeline on a wgpu device."""

    def __init__(
        self,
        device: wgpu.GPUDevice,
        modules: dict[str, tuple[wgpu.GPUShaderModule, str]],
        n: int,
        row_ptr: np.ndarray,
        neighbors: np.ndarray,
        pinned: np.ndarray,
        cfg: LimbaConfig,
        ro_as_rw: bool = False,
    ):
        self.device = device
        self.n = n
        self.num_groups = (n + 127) // 128

        ro_type = wgpu.BufferBindingType.storage if ro_as_rw else wgpu.BufferBindingType.read_only_storage
        # Build shared explicit 8-binding bind-group layout (identical across GLSL, HLSL, WGSL)
        bgl_entries = [
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": ro_type}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": ro_type}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 4, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": ro_type}},
            {"binding": 5, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": ro_type}},
            {"binding": 6, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 7, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
        ]
        bgl = device.create_bind_group_layout(entries=bgl_entries)
        playout = device.create_pipeline_layout(bind_group_layouts=[bgl])

        self.pipelines = {
            entry: device.create_compute_pipeline(
                layout=playout,
                compute={"module": mod, "entry_point": ep},
            )
            for entry, (mod, ep) in modules.items()
        }

        params_bytes = struct.pack(
            "<IIffffffffff",
            n,
            cfg.memory_m,
            cfg.neumann_w,
            cfg.c_strain,
            cfg.eta_up,
            cfg.eta_down,
            cfg.spike_snap,
            cfg.lm_damp,
            cfg.cos_min,
            cfg.kink_thresh,
            cfg.max_step,
            cfg.initial_scale,
        )
        self.buf_params = device.create_buffer_with_data(data=params_bytes, usage=wgpu.BufferUsage.UNIFORM)

        vec3_bytes = n * 3 * 4
        self.buf_grad = device.create_buffer(
            size=vec3_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        )
        self.buf_prev = device.create_buffer(
            size=vec3_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        )
        self.buf_out = device.create_buffer(
            size=vec3_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )

        topo = np.concatenate([row_ptr.astype(np.uint32), neighbors.astype(np.uint32)])
        if topo.size == 0:
            topo = np.zeros(1, dtype=np.uint32)
        self.buf_topo = device.create_buffer_with_data(data=topo.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        off_deg = (row_ptr[1:] - row_ptr[:-1]).astype(np.float32)
        vert_meta = np.zeros((n, 4), dtype=np.float32)
        vert_meta[:, 0] = 1.0 / (off_deg + 1.0)
        vert_meta[:, 1] = np.where(off_deg > 0.0, 1.0 / np.sqrt(np.maximum(off_deg, 1.0)), 0.0)
        vert_meta[:, 2] = np.where(pinned, 0.0, 1.0)
        self.buf_meta = device.create_buffer_with_data(data=vert_meta.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        st_init = np.zeros(ST_HDR + 79 * n, dtype=np.float32)
        st_init[3] = 1.0 / (1.0 + cfg.neumann_w)
        st_init[ST_HDR : ST_HDR + n] = 1.0
        self.buf_st = device.create_buffer_with_data(
            data=st_init.tobytes(), usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )

        red_init = np.zeros(RED_SIZE + RED_SIZE * self.num_groups, dtype=np.float32)
        self.buf_red = device.create_buffer_with_data(data=red_init.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        self.bind_group = device.create_bind_group(
            layout=bgl,
            entries=[
                {"binding": 0, "resource": {"buffer": self.buf_params}},
                {"binding": 1, "resource": {"buffer": self.buf_grad}},
                {"binding": 2, "resource": {"buffer": self.buf_prev}},
                {"binding": 3, "resource": {"buffer": self.buf_out}},
                {"binding": 4, "resource": {"buffer": self.buf_topo}},
                {"binding": 5, "resource": {"buffer": self.buf_meta}},
                {"binding": 6, "resource": {"buffer": self.buf_st}},
                {"binding": 7, "resource": {"buffer": self.buf_red}},
            ],
        )

    def begin_step(self) -> None:
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_bind_group(0, self.bind_group)
        cp.set_pipeline(self.pipelines["limba_begin_step"])
        cp.dispatch_workgroups(1, 1, 1)
        cp.end()
        self.device.queue.submit([enc.finish()])

    def iterate(self, grad_np: np.ndarray, prev_delta_np: np.ndarray | None = None) -> np.ndarray:
        self.device.queue.write_buffer(self.buf_grad, 0, np.ascontiguousarray(grad_np, dtype=np.float32).tobytes())
        if prev_delta_np is not None:
            self.device.queue.write_buffer(
                self.buf_prev, 0, np.ascontiguousarray(prev_delta_np, dtype=np.float32).tobytes()
            )
        enc = self.device.create_command_encoder()
        # Separate compute passes enforce explicit storage-buffer memory barriers across all WebGPU/Vulkan drivers
        for name, groups in (
            ("limba_k1_prep_curv_reduce", self.num_groups),
            ("limba_k2_scalar_loop1", 1),
            ("limba_k3_curv_whiten", self.num_groups),
            ("limba_k4_neumann_reduce", self.num_groups),
            ("limba_k5_scalar_loop2", 1),
            ("limba_k6_finish", self.num_groups),
        ):
            cp = enc.begin_compute_pass()
            cp.set_bind_group(0, self.bind_group)
            cp.set_pipeline(self.pipelines[name])
            cp.dispatch_workgroups(groups, 1, 1)
            cp.end()
        if prev_delta_np is None:
            enc.copy_buffer_to_buffer(self.buf_out, 0, self.buf_prev, 0, self.n * 3 * 4)
        self.device.queue.submit([enc.finish()])
        raw = self.device.queue.read_buffer(self.buf_out)
        return np.frombuffer(raw, dtype=np.float32).reshape(self.n, 3).copy()


def build_grid(nx: int, ny: int):
    n = nx * ny
    adj = [set() for _ in range(n)]
    H = np.zeros((n, n), dtype=np.float32)
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            H[u, u] += 1e-2
            mult = 100.0 if i >= nx // 2 else 1.0
            if i + 1 < nx:
                v = (i + 1) * ny + j
                adj[u].add(v); adj[v].add(u)
                H[u, u] += mult; H[v, v] += mult; H[u, v] -= mult; H[v, u] -= mult
            if j + 1 < ny:
                v = i * ny + (j + 1)
                adj[u].add(v); adj[v].add(u)
                H[u, u] += mult; H[v, v] += mult; H[u, v] -= mult; H[v, u] -= mult
    rp = [0]
    nb = []
    for i in range(n):
        row = sorted(adj[i])
        nb.extend(row)
        rp.append(len(nb))
    pinned = np.zeros(n, dtype=bool)
    pinned[:ny] = True

    torch.manual_seed(0)
    gx = torch.linspace(0, 1, nx)[:, None].expand(nx, ny).reshape(-1)
    gy = torch.linspace(0, 1, ny)[None, :].expand(nx, ny).reshape(-1)
    x0 = (
        torch.stack([0.1 * gx**2, 0.1 * torch.sin(math.pi * gy) * gx, 0.05 * gx], dim=-1)
        + 0.01 * torch.randn(n, 3)
    ).numpy()
    x0[pinned] = 0.0
    return n, np.array(rp, dtype=np.int64), np.array(nb, dtype=np.int64), pinned, H, x0


def verify_backend(
    label: str,
    device: wgpu.GPUDevice,
    modules: dict[str, tuple[wgpu.GPUShaderModule, str]],
    ro_as_rw: bool = False,
) -> None:
    # 1. Parity vs LimbaTorch at memory_m = 6 and memory_m = 8 on 16x16 100:1 jump quadratic
    n, rp, nb, pinned, H, x0 = build_grid(16, 16)
    e0 = float(0.5 * np.sum(x0 * (H @ x0)))

    for mem_m in (6, 8):
        cfg = LimbaConfig(memory_m=mem_m, max_step=1.0)
        ref = LimbaTorch(n, torch.from_numpy(rp), torch.from_numpy(nb), torch.from_numpy(pinned), cfg)
        gpu = ShaderLimbaRunner(device, modules, n, rp, nb, pinned, cfg, ro_as_rw=ro_as_rw)

        x_ref = torch.from_numpy(x0.copy())
        x_gpu = x0.copy()
        H_t = torch.from_numpy(H)

        ref.begin_step()
        gpu.begin_step()
        max_rel15 = 0.0
        for it in range(1, 61):
            d_ref = ref.iterate(H_t @ x_ref)
            x_ref = x_ref + d_ref
            g_gpu = (H_t @ torch.from_numpy(x_gpu)).numpy()
            d_gpu = gpu.iterate(g_gpu)
            x_gpu = x_gpu + d_gpu
            if it <= 15:
                rel = float(np.linalg.norm(x_ref.numpy() - x_gpu) / (np.linalg.norm(x_ref.numpy()) + 1e-12))
                max_rel15 = max(max_rel15, rel)

        e_ref = float(0.5 * (x_ref * (H_t @ x_ref)).sum().item()) / e0
        e_gpu = float(0.5 * np.sum(x_gpu * (H @ x_gpu))) / e0
        print(f"  [{label:4s} m={mem_m}] E60/E0 ref={e_ref:.3e} gpu={e_gpu:.3e}, max_rel(<=15)={max_rel15:.3e}")
        assert max_rel15 < 1e-4, f"{label} m={mem_m} parity failed: max_rel15={max_rel15}"
        assert e_gpu < 5e-4, f"{label} m={mem_m} convergence failed: E60/E0={e_gpu}"

    # 2. Multi-block (32x32 = 1024 verts = 8 workgroups) 5-run bit-exact determinism with active m=6 history
    dn, drp, dnb, dpin, dH, dx0 = build_grid(32, 32)
    dcfg = LimbaConfig(memory_m=6, max_step=1.0)
    runs = []
    for _ in range(5):
        runner = ShaderLimbaRunner(device, modules, dn, drp, dnb, dpin, dcfg, ro_as_rw=ro_as_rw)
        x = dx0.copy()
        runner.begin_step()
        for _it in range(15):
            x = x + runner.iterate(dH @ x)
        st_raw = device.queue.read_buffer(runner.buf_st, 0, 16)
        hist_len = int(np.frombuffer(st_raw, dtype=np.float32)[2])
        assert hist_len == dcfg.memory_m, f"{label} expected active hist_len={dcfg.memory_m}, got {hist_len}"
        runs.append(x)
    for ri in range(1, len(runs)):
        assert np.array_equal(runs[0], runs[ri]), (
            f"{label} non-deterministic on run {ri}: max_diff={np.max(np.abs(runs[0] - runs[ri])):.3e}"
        )
    print(f"  [{label:4s} det] 32x32 (8 workgroups, 5 runs, hist_len={dcfg.memory_m}) bit-exact (max_diff=0.0) OK")


def main() -> int:
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    assert adapter is not None, "No WebGPU/Vulkan adapter found"
    device = adapter.request_device_sync()
    print(f"GPU Shader Execution Suite on: {adapter.info['device']} ({adapter.info['backend_type']})")

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        verify_backend("GLSL", device, compile_glsl_modules(device, tmp))
        verify_backend("HLSL", device, compile_hlsl_modules(device, tmp), ro_as_rw=True)
        verify_backend("WGSL", device, compile_wgsl_modules(device))

    print("ALL GPU SHADER EXECUTION, PARITY, AND DETERMINISM TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
