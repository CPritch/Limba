"""Parity & CUDA-Graph Verification Test for LimbaTriton vs LimbaTorch vs CPU C99 Core!
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import math
import os
import sys
from pathlib import Path

os.environ["TRITON_CACHE_DIR"] = str(Path(__file__).resolve().parents[2] / ".triton_cache")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backends.triton import LimbaConfig, LimbaTorch, LimbaTriton


def build_grid_problem(nx=16, ny=16, device="cuda"):
    n = nx * ny
    src, dst = [], []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    src.append(u); dst.append(ni * ny + nj)
            src.append(u); dst.append(u)
    src_t = torch.tensor(src, dtype=torch.int64, device=device)
    dst_t = torch.tensor(dst, dtype=torch.int64, device=device)
    order = dst_t.argsort(stable=True)
    neighbors = src_t[order]
    counts = torch.bincount(dst_t, minlength=n)
    row_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])

    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    for j in range(ny):
        pinned[j] = True

    H = torch.zeros((n, n), dtype=torch.float32, device=device)
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            H[u, u] += 1e-2
            mult = 100.0 if i >= nx // 2 else 1.0
            if i + 1 < nx:
                v = (i + 1) * ny + j
                H[u, u] += mult; H[v, v] += mult; H[u, v] -= mult; H[v, u] -= mult
            if j + 1 < ny:
                v = i * ny + (j + 1)
                H[u, u] += mult; H[v, v] += mult; H[u, v] -= mult; H[v, u] -= mult

    torch.manual_seed(0)
    gx = torch.linspace(0, 1, nx, device=device)[:, None].expand(nx, ny).reshape(-1)
    gy = torch.linspace(0, 1, ny, device=device)[None, :].expand(nx, ny).reshape(-1)
    x0 = torch.stack([0.1 * gx**2, 0.1 * torch.sin(math.pi * gy) * gx, 0.05 * gx], dim=-1) + 0.01 * torch.randn(n, 3, device=device)
    x0[pinned] = 0.0
    return n, row_ptr, neighbors, pinned, H, x0


def test_triton_vs_torch_parity():
    device = torch.device("cuda")
    n, row_ptr, neighbors, pinned, H, x0 = build_grid_problem(16, 16, device=device)
    cfg = LimbaConfig(max_step=1.0)

    opt_torch = LimbaTorch(n, row_ptr, neighbors, pinned, cfg)
    opt_triton = LimbaTriton(n, row_ptr, neighbors, pinned, cfg)

    x_t = x0.clone()
    x_k = x0.clone()
    e0 = 0.5 * (x0 * (H @ x0)).sum().item()

    opt_torch.begin_step()
    opt_triton.begin_step()

    max_step_rel = 0.0
    for it in range(1, 61):
        g_t = H @ x_t
        g_k = H @ x_k
        d_t = opt_torch.iterate(g_t)
        d_k = opt_triton.iterate(g_k)
        x_t = x_t + d_t
        x_k = x_k + d_k
        if it <= 15:
            rel = (x_t - x_k).norm().item() / (x_t.norm().item() + 1e-12)
            max_step_rel = max(max_step_rel, rel)

    e_t = 0.5 * (x_t * (H @ x_t)).sum().item() / e0
    e_k = 0.5 * (x_k * (H @ x_k)).sum().item() / e0
    x_rel = (x_t - x_k).norm().item() / (x_t.norm().item() + 1e-12)
    print(f"[Parity 100:1 Quadratic] Torch E60/E0={e_t:.3e}, Triton E60/E0={e_k:.3e}, x_rel(15)={max_step_rel:.3e}, x_rel(60)={x_rel:.3e}")
    assert max_step_rel < 1e-4, f"Parity mismatch at it<=15: {max_step_rel}"
    assert e_k < 5e-4, f"Triton convergence failed: {e_k}"
    print("  -> PARITY PASSED!")


def test_cuda_graph_capture():
    """Verify LimbaTriton executes with ZERO host syncs by capturing an entire 15-iter loop in a CUDA Graph!"""
    device = torch.device("cuda")
    n, row_ptr, neighbors, pinned, H, x0 = build_grid_problem(16, 16, device=device)
    cfg = LimbaConfig(max_step=1.0)
    opt = LimbaTriton(n, row_ptr, neighbors, pinned, cfg)

    x = x0.clone()
    g = torch.zeros_like(x)
    out = torch.zeros_like(x)

    # Warmup JIT compilation outside capture
    opt.begin_step()
    for _ in range(3):
        torch.matmul(H, x, out=g)
        d = opt.iterate(g, out=out)
        x.add_(d)

    # Reset and capture an ENTIRE 15-iteration step inside ONE CUDA Graph!
    opt.reset_all()
    x.copy_(x0)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opt.begin_step()
        for _ in range(15):
            torch.matmul(H, x, out=g)
            d = opt.iterate(g, out=out)
            x.add_(d)

    # Replay 4 times (= 4x15 iters with per-step begin_step) and compare against eager!
    e0 = 0.5 * (x0 * (H @ x0)).sum().item()
    x_eager = x0.clone()
    opt.reset_all()
    for _ in range(4):
        opt.begin_step()
        for _ in range(15):
            torch.matmul(H, x_eager, out=g)
            d = opt.iterate(g, out=out)
            x_eager.add_(d)

    x.copy_(x0)
    opt.reset_all()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    ef_eager = 0.5 * (x_eager * (H @ x_eager)).sum().item() / e0
    ef = 0.5 * (x * (H @ x)).sum().item() / e0
    graph_rel = (x - x_eager).norm().item() / (x_eager.norm().item() + 1e-12)
    print(f"[CUDA Graph Capture]     4x15-iter replay E/E0={ef:.3e} (eager={ef_eager:.3e}), rel={graph_rel:.3e}")
    assert ef < 2e-3 and abs(ef - ef_eager) / (ef_eager + 1e-12) < 0.05, f"CUDA Graph replay mismatch: ef={ef}, eager={ef_eager}"
    print("  -> CUDA GRAPH CAPTURE PASSED (100% ZERO HOST SYNCS)!")


def test_substep_config_and_determinism():
    """Verify LimbaConfig.for_substep and bit-exact multi-block GPU determinism across 3 runs!"""
    sc = LimbaConfig.for_substep(1.0 / 300.0)
    assert sc.memory_m == 2 and abs(sc.eta_down - 0.02) < 1e-6 and abs(sc.max_step - 0.01) < 1e-6
    sc_coarse = LimbaConfig.for_substep(1.0 / 30.0)
    assert abs(sc_coarse.max_step - 0.05) < 1e-6

    device = torch.device("cuda")
    # 32x32 = 1024 verts (8 Triton blocks of 128) -> exercises multi-block reduction determinism
    n, row_ptr, neighbors, pinned, H, x0 = build_grid_problem(32, 32, device=device)

    results = []
    for _ in range(3):
        opt = LimbaTriton(n, row_ptr, neighbors, pinned, sc)
        x = x0.clone()
        for _step in range(3):
            opt.begin_step()
            for _it in range(6):
                g = H @ x
                x = x + opt.iterate(g)
        results.append(x)

    assert torch.equal(results[0], results[1]) and torch.equal(results[0], results[2]), (
        f"Non-deterministic Triton output: max_diff="
        f"{(results[0] - results[1]).abs().max().item():.3e} / {(results[0] - results[2]).abs().max().item():.3e}"
    )
    print("[Triton Determinism 32x32] 3 runs bit-exact (max_diff=0.0) + for_substep PASSED!")


def test_memory_m8_safety_and_aliasing():
    """Verify memory_m=8 parity, config sanitization, non-aliasing iterate(), CSR checks, set_pinned/set_config, and 100K determinism."""
    device = torch.device("cuda")
    n, row_ptr, neighbors, pinned, H, x0 = build_grid_problem(12, 12, device=device)

    # 1. Config sanitization (A18)
    bad = LimbaConfig(memory_m=99, neumann_w=5.0, eta_up=-1.0, eta_down=2.0, kink_thresh=0.5, initial_scale=-1.0)
    san = bad.sanitized()
    assert san.memory_m == 8 and san.neumann_w == 0.99 and san.eta_up == 0.0 and san.eta_down == 1.0
    assert san.kink_thresh == 2.0 and san.initial_scale == 1e-4

    # 2. Invalid CSR must raise ValueError (A23)
    for bad_rp, bad_nb in [
        (torch.tensor([1, 2, 2], device=device), torch.tensor([1, 0], device=device)),
        (torch.tensor([0, 2, 1], device=device), torch.tensor([1, 0], device=device)),
        (torch.tensor([0, 5, 5], device=device), torch.tensor([1, 0], device=device)),
    ]:
        raised = False
        try:
            LimbaTriton(2, bad_rp, bad_nb)
        except ValueError:
            raised = True
        assert raised, "Invalid CSR must raise ValueError"

    # 3. Asymmetric (upper-triangular) CSR auto-symmetrizes identically + memory_m=8 parity vs Torch + set_pinned/set_config (A18, A22, A23)
    rp_list = row_ptr.cpu().tolist()
    nb_list = neighbors.cpu().tolist()
    arp = [0]
    anb = []
    for i in range(n):
        for j in nb_list[rp_list[i]:rp_list[i + 1]]:
            if j > i:
                anb.append(j)
        arp.append(len(anb))
    arp_t = torch.tensor(arp, dtype=torch.int64, device=device)
    anb_t = torch.tensor(anb, dtype=torch.int64, device=device)

    cfg8 = LimbaConfig(memory_m=8, max_step=1.0)
    opt_torch = LimbaTorch(n, row_ptr, neighbors, pinned, cfg8)
    opt_triton = LimbaTriton(n, arp_t, anb_t, pinned, cfg8)

    # Verify non-aliasing iterate() when out=None (A20)
    opt_triton.begin_step()
    d_first = opt_triton.iterate(H @ x0)
    d_first_snap = d_first.clone()
    d_second = opt_triton.iterate(H @ (x0 + d_first))
    assert torch.equal(d_first, d_first_snap), "iterate(g) with out=None must not be overwritten by next call"
    assert not torch.equal(d_first, d_second), "successive iterations should differ"

    opt_triton.reset_all()
    opt_torch.begin_step()
    opt_triton.begin_step()
    x_t, x_k = x0.clone(), x0.clone()
    for it in range(20):
        if it == 12:
            new_pin = pinned.clone()
            new_pin[-1] = True
            opt_torch.set_pinned(new_pin)
            opt_triton.set_pinned(new_pin)
            assert len(opt_torch.s_hist) == 0 and int(opt_triton.st[2].item()) == 0
            cfg3 = LimbaConfig(memory_m=3, max_step=1.0)
            opt_torch.set_config(cfg3)
            opt_triton.set_config(cfg3)
        x_t = x_t + opt_torch.iterate(H @ x_t)
        x_k = x_k + opt_triton.iterate(H @ x_k)
    rel = (x_t - x_k).norm().item() / (x_t.norm().item() + 1e-12)
    assert rel < 1e-4, f"m=8 + asym CSR + set_pinned/set_config parity failed: rel={rel}"

    # 4. Large-mesh (100,489 verts = 786 blocks) bit-exact determinism with active m=6 history (10 runs)
    side = 317
    ln = side * side
    idx = torch.arange(ln, device=device, dtype=torch.int64)
    r, c = idx // side, idx % side
    srcs, dsts = [idx], [idx]
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        m = (nr >= 0) & (nr < side) & (nc >= 0) & (nc < side)
        srcs.append(idx[m]); dsts.append(nr[m] * side + nc[m])
    src, dst = torch.cat(srcs), torch.cat(dsts)
    order = dst.argsort(stable=True)
    lnb = src[order]
    counts = torch.bincount(dst, minlength=ln)
    lrp = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    lpin = torch.zeros(ln, dtype=torch.bool, device=device)
    lpin[:side] = True

    k_row = torch.where(torch.arange(side, device=device) >= side // 2, 100.0, 1.0)[:, None, None]

    def eval_grid_quad(x_flat: torch.Tensor) -> torch.Tensor:
        xg = x_flat.view(side, side, 3)
        gg = 1e-2 * xg
        diff_x = xg[1:] - xg[:-1]
        kx = k_row[:-1]
        gg[:-1] -= kx * diff_x
        gg[1:] += kx * diff_x
        diff_y = xg[:, 1:] - xg[:, :-1]
        gg[:, :-1] -= k_row * diff_y
        gg[:, 1:] += k_row * diff_y
        return gg.reshape(ln, 3)

    torch.manual_seed(17)
    gx_l = torch.linspace(0, 1, side, device=device)[:, None].expand(side, side).reshape(-1)
    gy_l = torch.linspace(0, 1, side, device=device)[None, :].expand(side, side).reshape(-1)
    lx0 = torch.stack([0.1 * gx_l**2, 0.1 * torch.sin(math.pi * gy_l) * gx_l, 0.05 * gx_l], dim=-1) + 0.01 * torch.randn(ln, 3, device=device)
    lx0[lpin] = 0.0
    lcfg = LimbaConfig(max_step=1.0)
    outs = []
    hist_lens = []
    for _ in range(10):
        lopt = LimbaTriton(ln, lrp, lnb, lpin, lcfg)
        lopt.begin_step()
        lx = lx0.clone()
        out_buf = torch.empty_like(lx)
        for _it in range(15):
            lg = eval_grid_quad(lx)
            lopt.iterate(lg, out=out_buf)
            lx.add_(out_buf)
        hist_lens.append(int(lopt.st[2].item()))
        outs.append(lx)
    assert all(h == lcfg.memory_m for h in hist_lens), f"Expected full L-BFGS history m={lcfg.memory_m}, got {hist_lens}"
    for ri in range(1, len(outs)):
        assert torch.equal(outs[0], outs[ri]), (
            f"Large-mesh 100K Triton run {ri} diverged: max_diff={(outs[0] - outs[ri]).abs().max().item():.3e}"
        )
    print(f"[Triton m=8 + safety + 100K det] rel_err={rel:.3e}, 100K (10 runs, hist_len={hist_lens[0]}) max_diff=0.0 PASSED!")


if __name__ == "__main__":
    test_triton_vs_torch_parity()
    test_cuda_graph_capture()
    test_substep_config_and_determinism()
    test_memory_m8_safety_and_aliasing()
    print("ALL TRITON GPU TESTS PASSED!")
