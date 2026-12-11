"""Fused GPU Triton Backend for Limba — Zero Host Syncs, CUDA-Graph Ready!
SPDX-License-Identifier: MIT OR Apache-2.0
Copyright (c) 2026 Charles Pritchard (CPritch)

Architecture: 6 ultra-lightweight Triton kernels (4 streaming over N vertices + 2 single-CTA scalar kernels)
implementing the EXACT Scalar-Loop Compact L-BFGS (Byrd-Nocedal-Schnabel 1994) with:
  - Coalesced SoA neighbor table (degree, padded) matching zero-overhead GPU memory access
  - Fixed M<=8 ring buffer in GPU global memory (zero host allocations, zero .item() CPU syncs!)
  - Strictly SPD Whitened Symmetric Neumann preconditioner H_0 = D_h^{-1/2} (I + w A_sym) D_h^{-1/2}
  - Exact Levenberg-Marquardt damped L-BFGS curvature + Rayleigh H_0 calibration + descent safeguard

Run standalone via `LimbaTriton.iterate(grad, prev_delta)`.
"""

import torch
import triton
import triton.language as tl

from .limba_torch import LIMBA_MAX_M, LimbaConfig, build_off_diag_csr

_MAX_M = LIMBA_MAX_M  # 8 (unified across all backends)
_RED_SIZE = 48        # 0..9 scalars, 10..17 Sg, 18..25 Sy, 26..33 uY, 34..41 Yr0, 42 ug
_ST_SIZE = 128        # 0..15 scalars, 16..23 order, 24..31 rho, 32..39 sy, 40..47 a, 48..55 c, 64..127 gram(8x8)
_RED_BLOCK = 256

MAX_M = tl.constexpr(8)
RED_SIZE = tl.constexpr(48)
RED_BLOCK = tl.constexpr(256)


@triton.jit
def _reduce_sum_row(PARTIALS, slot, NUM_BLOCKS):
    """Bit-deterministic parallel float64 reduction over a contiguous row PARTIALS[slot, 0..NUM_BLOCKS-1]."""
    offs = tl.arange(0, RED_BLOCK)
    acc = tl.zeros((RED_BLOCK,), dtype=tl.float64)
    row_base = slot * NUM_BLOCKS
    b = 0
    while b < NUM_BLOCKS:
        idx = b + offs
        m = idx < NUM_BLOCKS
        acc += tl.load(PARTIALS + row_base + idx, mask=m, other=0.0).to(tl.float64)
        b += RED_BLOCK
    return tl.sum(acc, 0).to(tl.float32)


@triton.jit
def _reduce_max_row(PARTIALS, slot, NUM_BLOCKS):
    """Bit-deterministic parallel float32 max reduction over PARTIALS[slot, 0..NUM_BLOCKS-1]."""
    offs = tl.arange(0, RED_BLOCK)
    mx = tl.zeros((RED_BLOCK,), dtype=tl.float32)
    row_base = slot * NUM_BLOCKS
    b = 0
    while b < NUM_BLOCKS:
        idx = b + offs
        m = idx < NUM_BLOCKS
        v = tl.load(PARTIALS + row_base + idx, mask=m, other=0.0)
        mx = tl.maximum(mx, v)
        b += RED_BLOCK
    return tl.max(mx, 0)


@triton.jit
def _k1_prep_curv_reduce(
    G_IN, U_IN, LAST_G, LAST_P, PIN,
    NEIGHBORS, BLOCK_DEG, INV_DEG_SELF,
    S_BUF, Y_BUF,
    G_OUT, U_OUT, Y_OUT, DEN2_OUT, Y2_OUT,
    ST, PARTIALS,
    N, NUM_BLOCKS, PADDED: tl.constexpr, USE_U_IN: tl.constexpr,
    C_STRAIN: tl.constexpr, BM: tl.constexpr,
):
    """Pass 1: Mask g/u, compute y = g - last_g, strain-inclusive denom2 via 1-hop gather of u,
    and store per-block partial reductions into SoA PARTIALS[slot, pid] (zero atomics, 100% deterministic)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    is_pin = tl.load(PIN + rows, valid, 1) != 0
    free = valid & (~is_pin)

    gx = tl.where(free, tl.load(G_IN + rows * 3 + 0, valid, 0.0), 0.0)
    gy = tl.where(free, tl.load(G_IN + rows * 3 + 1, valid, 0.0), 0.0)
    gz = tl.where(free, tl.load(G_IN + rows * 3 + 2, valid, 0.0), 0.0)
    tl.store(G_OUT + rows * 3 + 0, gx, valid)
    tl.store(G_OUT + rows * 3 + 1, gy, valid)
    tl.store(G_OUT + rows * 3 + 2, gz, valid)

    gn2 = gx * gx + gy * gy + gz * gz
    tl.store(PARTIALS + 0 * NUM_BLOCKS + pid, tl.sum(gn2, 0))
    tl.store(PARTIALS + 1 * NUM_BLOCKS + pid, tl.max(gn2, 0))

    step_iter = tl.load(ST + 0)
    if step_iter > 0.5:
        lgx = tl.load(LAST_G + rows * 3 + 0, valid, 0.0)
        lgy = tl.load(LAST_G + rows * 3 + 1, valid, 0.0)
        lgz = tl.load(LAST_G + rows * 3 + 2, valid, 0.0)
        yx = tl.where(free, gx - lgx, 0.0)
        yy = tl.where(free, gy - lgy, 0.0)
        yz = tl.where(free, gz - lgz, 0.0)
        tl.store(Y_OUT + rows * 3 + 0, yx, valid)
        tl.store(Y_OUT + rows * 3 + 1, yy, valid)
        tl.store(Y_OUT + rows * 3 + 2, yz, valid)

        U_SRC = U_IN if USE_U_IN else LAST_P
        ux = tl.where(free, tl.load(U_SRC + rows * 3 + 0, valid, 0.0), 0.0)
        uy = tl.where(free, tl.load(U_SRC + rows * 3 + 1, valid, 0.0), 0.0)
        uz = tl.where(free, tl.load(U_SRC + rows * 3 + 2, valid, 0.0), 0.0)
        tl.store(U_OUT + rows * 3 + 0, ux, valid)
        tl.store(U_OUT + rows * 3 + 1, uy, valid)
        tl.store(U_OUT + rows * 3 + 2, uz, valid)

        u2 = ux * ux + uy * uy + uz * uz
        y2 = yx * yx + yy * yy + yz * yz
        sy = ux * yx + uy * yy + uz * yz
        ug = ux * gx + uy * gy + uz * gz
        tl.store(PARTIALS + 2 * NUM_BLOCKS + pid, tl.sum(u2, 0))
        tl.store(PARTIALS + 3 * NUM_BLOCKS + pid, tl.sum(y2, 0))
        tl.store(PARTIALS + 4 * NUM_BLOCKS + pid, tl.sum(sy, 0))
        tl.store(PARTIALS + 42 * NUM_BLOCKS + pid, tl.sum(ug, 0))

        if C_STRAIN > 0.0:
            sx = ux
            sy_n = uy
            sz = uz
            su2 = u2
            deg_lim = tl.load(BLOCK_DEG + pid)
            for slot in range(deg_lim):
                nbr = tl.load(NEIGHBORS + slot * PADDED + rows)
                n_ok = nbr < N
                n_pin = tl.load(PIN + nbr, n_ok, 1) != 0
                n_free = n_ok & (~n_pin)
                nux = tl.where(n_free, tl.load(U_SRC + nbr * 3 + 0, n_ok, 0.0), 0.0)
                nuy = tl.where(n_free, tl.load(U_SRC + nbr * 3 + 1, n_ok, 0.0), 0.0)
                nuz = tl.where(n_free, tl.load(U_SRC + nbr * 3 + 2, n_ok, 0.0), 0.0)
                sx += nux
                sy_n += nuy
                sz += nuz
                su2 += nux * nux + nuy * nuy + nuz * nuz
            inv_d = tl.load(INV_DEG_SELF + rows, valid, 1.0)
            ubx = sx * inv_d
            uby = sy_n * inv_d
            ubz = sz * inv_d
            u2b = su2 * inv_d
            strain2 = tl.maximum(u2 - 2.0 * (ux * ubx + uy * uby + uz * ubz) + u2b, 0.0)
            den2 = tl.where(free, u2 + C_STRAIN * strain2, 0.0)
        else:
            den2 = u2

        tl.store(DEN2_OUT + rows, den2, valid)
        tl.store(Y2_OUT + rows, y2, valid)
        tl.store(PARTIALS + 5 * NUM_BLOCKS + pid, tl.sum(den2, 0))
        tl.store(PARTIALS + 6 * NUM_BLOCKS + pid, tl.sum(y2, 0))

        hist_len = tl.load(ST + 2).to(tl.int32)
        stride = PADDED * 3
        for k in range(MAX_M):
            if k < hist_len:
                sl = tl.load(ST + 16 + k).to(tl.int32)
                base = sl * stride
                skx = tl.load(S_BUF + base + rows * 3 + 0, valid, 0.0)
                sky = tl.load(S_BUF + base + rows * 3 + 1, valid, 0.0)
                skz = tl.load(S_BUF + base + rows * 3 + 2, valid, 0.0)
                ykx = tl.load(Y_BUF + base + rows * 3 + 0, valid, 0.0)
                yky = tl.load(Y_BUF + base + rows * 3 + 1, valid, 0.0)
                ykz = tl.load(Y_BUF + base + rows * 3 + 2, valid, 0.0)
                tl.store(PARTIALS + (10 + sl) * NUM_BLOCKS + pid, tl.sum(skx * gx + sky * gy + skz * gz, 0))
                tl.store(PARTIALS + (18 + sl) * NUM_BLOCKS + pid, tl.sum(skx * yx + sky * yy + skz * yz, 0))
                tl.store(PARTIALS + (26 + sl) * NUM_BLOCKS + pid, tl.sum(ux * ykx + uy * yky + uz * ykz, 0))


@triton.jit
def _k2_scalar_loop1(
    ST, RED, PARTIALS, NUM_BLOCKS, N,
    MEM_M: tl.constexpr, W_NEU: tl.constexpr, LM_DAMP: tl.constexpr,
    COS_MIN: tl.constexpr, KINK_THRESH: tl.constexpr,
    MAX_STEP: tl.constexpr, INIT_SCALE: tl.constexpr,
):
    """Pass 2 (1 CTA): Parallel bit-deterministic float64 reduction, ring-buffer update, and Scalar Loop 1."""
    step_iter = tl.load(ST + 0)
    has_h = tl.load(ST + 1)
    hist_len = tl.load(ST + 2).to(tl.int32)
    g_prev_norm = tl.load(ST + 4)

    g_norm2 = _reduce_sum_row(PARTIALS, 0, NUM_BLOCKS)
    g_vmax2 = _reduce_max_row(PARTIALS, 1, NUM_BLOCKS)
    tl.store(RED + 0, g_norm2)
    tl.store(RED + 1, g_vmax2)

    if step_iter > 0.5:
        tl.store(RED + 2, _reduce_sum_row(PARTIALS, 2, NUM_BLOCKS))
        tl.store(RED + 3, _reduce_sum_row(PARTIALS, 3, NUM_BLOCKS))
        tl.store(RED + 4, _reduce_sum_row(PARTIALS, 4, NUM_BLOCKS))
        tl.store(RED + 5, _reduce_sum_row(PARTIALS, 5, NUM_BLOCKS))
        tl.store(RED + 6, _reduce_sum_row(PARTIALS, 6, NUM_BLOCKS))
        tl.store(RED + 42, _reduce_sum_row(PARTIALS, 42, NUM_BLOCKS))
        for k in range(MAX_M):
            if k < hist_len:
                sl = tl.load(ST + 16 + k).to(tl.int32)
                tl.store(RED + 10 + sl, _reduce_sum_row(PARTIALS, 10 + sl, NUM_BLOCKS))
                tl.store(RED + 18 + sl, _reduce_sum_row(PARTIALS, 18 + sl, NUM_BLOCKS))
                tl.store(RED + 26 + sl, _reduce_sum_row(PARTIALS, 26 + sl, NUM_BLOCKS))

    g_norm = tl.sqrt(tl.maximum(g_norm2, 0.0))
    g_vmax = tl.sqrt(tl.maximum(g_vmax2, 0.0))
    tl.store(ST + 15, g_norm)

    # Zero gradient shortcut
    if g_norm < 1e-20:
        tl.store(ST + 8, 2.0)  # zero output mode
        tl.store(ST + 5, -1.0)
        tl.store(ST + 13, 0.0)
        tl.store(ST + 0, step_iter + 1.0)
        tl.store(ST + 4, 0.0)
        return

    # Cold start (it == 0 and !has_h)
    if (step_iter < 0.5) & (has_h < 0.5):
        sc = -INIT_SCALE / (g_vmax + 1e-12)
        if (MAX_STEP > 0.0) & (tl.abs(sc) * g_vmax > MAX_STEP):
            sc = -MAX_STEP / (g_vmax + 1e-12)
        tl.store(ST + 8, 1.0)  # cold start mode
        tl.store(ST + 9, sc)
        tl.store(ST + 5, -1.0)
        tl.store(ST + 13, 0.0)
        tl.store(ST + 0, step_iter + 1.0)
        tl.store(ST + 4, g_norm)
        return

    tl.store(ST + 8, 0.0)  # normal mode
    write_slot = -1
    kink = 0.0
    update_curv = 0.0

    # Zero a_slot[0..7]
    for sl in range(MAX_M):
        tl.store(ST + 40 + sl, 0.0)

    if step_iter > 0.5:
        u_norm = tl.sqrt(tl.maximum(tl.load(RED + 2), 0.0))
        y_norm = tl.sqrt(tl.maximum(tl.load(RED + 3), 0.0))
        sy = tl.load(RED + 4)
        sum_den2 = tl.load(RED + 5)
        sum_y2 = tl.load(RED + 6)

        if u_norm > 1e-20:
            update_curv = 1.0
            mean_den2 = sum_den2 / tl.maximum(N.to(tl.float32), 1.0)
            u_floor = 1e-14 * tl.maximum(mean_den2, 1e-22)
            h_glob = tl.sqrt(sum_y2 / tl.maximum(sum_den2, 1e-30))
            h_glob = tl.minimum(tl.maximum(h_glob, 1e-4), 1e10)
            tl.store(ST + 6, u_floor)
            tl.store(ST + 7, h_glob)

        if (g_prev_norm > 0.0) & (g_norm > KINK_THRESH * g_prev_norm):
            kink = 1.0
            hist_len = 0
        else:
            un_yn = u_norm * y_norm
            if (sy > COS_MIN * un_yn) & (un_yn > 1e-24):
                if hist_len < MEM_M:
                    new_slot = hist_len
                    tl.store(ST + 16 + hist_len, new_slot.to(tl.float32))
                    hist_len = hist_len + 1
                else:
                    new_slot = tl.load(ST + 16 + 0).to(tl.int32)
                    for k in range(MAX_M - 1):
                        if k < MEM_M - 1:
                            nxt = tl.load(ST + 16 + k + 1)
                            tl.store(ST + 16 + k, nxt)
                    tl.store(ST + 16 + MEM_M - 1, new_slot.to(tl.float32))

                write_slot = new_slot
                rho_new = 1.0 / (sy + LM_DAMP * un_yn + 1e-12)
                tl.store(ST + 24 + new_slot, rho_new)
                tl.store(ST + 32 + new_slot, sy)
                tl.store(RED + 10 + new_slot, tl.load(RED + 42))  # u_cur . g

                # Update Gram matrix row & column for new_slot
                tl.store(ST + 64 + new_slot * MAX_M + new_slot, sy)
                for k in range(MAX_M):
                    if k < hist_len - 1:
                        os = tl.load(ST + 16 + k).to(tl.int32)
                        tl.store(ST + 64 + os * MAX_M + new_slot, tl.load(RED + 18 + os))
                        tl.store(ST + 64 + new_slot * MAX_M + os, tl.load(RED + 26 + os))
            else:
                hist_len = 0

    tl.store(ST + 2, hist_len.to(tl.float32))
    tl.store(ST + 5, write_slot.to(tl.float32))
    tl.store(ST + 13, update_curv)
    tl.store(ST + 14, kink)
    if hist_len > 0:
        last_sl = tl.load(ST + 16 + hist_len - 1)
        tl.store(ST + 11, last_sl)
    else:
        tl.store(ST + 11, -1.0)

    # Exact Scalar Loop 1 (reverse chronological order i = hist_len-1 .. 0)
    for rev in range(MAX_M):
        i = hist_len - 1 - rev
        if i >= 0:
            si = tl.load(ST + 16 + i).to(tl.int32)
            sq = tl.load(RED + 10 + si)
            for j in range(MAX_M):
                if (j > i) & (j < hist_len):
                    sj = tl.load(ST + 16 + j).to(tl.int32)
                    aj = tl.load(ST + 40 + sj)
                    m_ij = tl.load(ST + 64 + si * MAX_M + sj)
                    sq -= aj * m_ij
            ai = tl.load(ST + 24 + si) * sq
            tl.store(ST + 40 + si, ai)

    # Reset Pass-4 reduction slots (RED[7..9] and RED[34..41])
    tl.store(RED + 7, 0.0)
    tl.store(RED + 8, 0.0)
    tl.store(RED + 9, 0.0)
    for sl in range(MAX_M):
        tl.store(RED + 34 + sl, 0.0)


@triton.jit
def _k3_curv_and_whiten(
    G_MASK, U_MASK, Y_CUR, DEN2, Y2, PIN, INV_SQRT_OFF_DEG,
    H_BUF, S_BUF, Y_BUF,
    WQ_OUT, QSELF_OUT, WYL_OUT, YLSELF_OUT, ISH_OUT,
    ST, N, PADDED: tl.constexpr,
    ETA_UP: tl.constexpr, ETA_DOWN: tl.constexpr, SPIKE_SNAP: tl.constexpr,
    BM: tl.constexpr,
):
    """Pass 3: Update h_i, write new (s, y) into ring buffer, form q = g - sum a_j Y_j,
    and whiten q & y_last for the 1-hop symmetric Neumann gather."""
    is_cold = tl.load(ST + 8)
    if is_cold > 0.5:
        return

    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    is_pin = tl.load(PIN + rows, valid, 1) != 0
    free = valid & (~is_pin)

    # 1. Update per-vertex curvature h_i
    hi = tl.load(H_BUF + rows, valid, 1.0)
    update_curv = tl.load(ST + 13)
    if update_curv > 0.5:
        has_h = tl.load(ST + 1)
        u_floor = tl.load(ST + 6)
        h_glob = tl.load(ST + 7)
        d2 = tl.load(DEN2 + rows, valid, 0.0)
        yv2 = tl.load(Y2 + rows, valid, 0.0)
        ok = (d2 > u_floor) & (yv2 > 1e-28)
        h_obs = tl.minimum(tl.maximum(tl.sqrt(yv2 / tl.maximum(d2, 1e-30)), 1e-4), 1e10)
        if has_h < 0.5:
            hi = tl.where(ok, h_obs, h_glob)
        else:
            eta = tl.where(h_obs > hi, ETA_UP, ETA_DOWN)
            log_p = tl.log(tl.maximum(hi, 1e-10))
            log_o = tl.log(tl.maximum(h_obs, 1e-10))
            h_new = tl.exp((1.0 - eta) * log_p + eta * log_o)
            if SPIKE_SNAP > 0.0:
                h_new = tl.where(h_obs > SPIKE_SNAP * h_new, h_obs, h_new)
            hi = tl.where(ok, h_new, hi)
        tl.store(H_BUF + rows, hi, valid)

    ish = tl.where(free, 1.0 / tl.sqrt(tl.maximum(hi, 1e-8)), 0.0)
    tl.store(ISH_OUT + rows, ish, valid)

    # 2. Write new (s, y) into ring buffer if accepted
    write_slot = tl.load(ST + 5).to(tl.int32)
    stride = PADDED * 3
    if write_slot >= 0:
        base = write_slot * stride
        tl.store(S_BUF + base + rows * 3 + 0, tl.load(U_MASK + rows * 3 + 0, valid, 0.0), valid)
        tl.store(S_BUF + base + rows * 3 + 1, tl.load(U_MASK + rows * 3 + 1, valid, 0.0), valid)
        tl.store(S_BUF + base + rows * 3 + 2, tl.load(U_MASK + rows * 3 + 2, valid, 0.0), valid)
        tl.store(Y_BUF + base + rows * 3 + 0, tl.load(Y_CUR + rows * 3 + 0, valid, 0.0), valid)
        tl.store(Y_BUF + base + rows * 3 + 1, tl.load(Y_CUR + rows * 3 + 1, valid, 0.0), valid)
        tl.store(Y_BUF + base + rows * 3 + 2, tl.load(Y_CUR + rows * 3 + 2, valid, 0.0), valid)

    # 3. Form q = g - sum_k a_k Y[slot_k] in registers!
    qx = tl.load(G_MASK + rows * 3 + 0, valid, 0.0)
    qy = tl.load(G_MASK + rows * 3 + 1, valid, 0.0)
    qz = tl.load(G_MASK + rows * 3 + 2, valid, 0.0)
    hist_len = tl.load(ST + 2).to(tl.int32)
    for k in range(MAX_M):
        if k < hist_len:
            sl = tl.load(ST + 16 + k).to(tl.int32)
            ak = tl.load(ST + 40 + sl)
            base = sl * stride
            qx -= ak * tl.load(Y_BUF + base + rows * 3 + 0, valid, 0.0)
            qy -= ak * tl.load(Y_BUF + base + rows * 3 + 1, valid, 0.0)
            qz -= ak * tl.load(Y_BUF + base + rows * 3 + 2, valid, 0.0)

    isd = tl.load(INV_SQRT_OFF_DEG + rows, valid, 0.0)
    q_s0 = qx * ish; q_s1 = qy * ish; q_s2 = qz * ish
    tl.store(QSELF_OUT + rows * 3 + 0, q_s0, valid)
    tl.store(QSELF_OUT + rows * 3 + 1, q_s1, valid)
    tl.store(QSELF_OUT + rows * 3 + 2, q_s2, valid)
    tl.store(WQ_OUT + rows * 3 + 0, q_s0 * isd, valid)
    tl.store(WQ_OUT + rows * 3 + 1, q_s1 * isd, valid)
    tl.store(WQ_OUT + rows * 3 + 2, q_s2 * isd, valid)

    # 4. Also whiten y_last for Rayleigh gamma calibration (if hist_len > 0)
    last_sl = tl.load(ST + 11).to(tl.int32)
    if last_sl >= 0:
        lbase = last_sl * stride
        ylx = tl.load(Y_BUF + lbase + rows * 3 + 0, valid, 0.0)
        yly = tl.load(Y_BUF + lbase + rows * 3 + 1, valid, 0.0)
        ylz = tl.load(Y_BUF + lbase + rows * 3 + 2, valid, 0.0)
        ys0 = ylx * ish; ys1 = yly * ish; ys2 = ylz * ish
        tl.store(YLSELF_OUT + rows * 3 + 0, ys0, valid)
        tl.store(YLSELF_OUT + rows * 3 + 1, ys1, valid)
        tl.store(YLSELF_OUT + rows * 3 + 2, ys2, valid)
        tl.store(WYL_OUT + rows * 3 + 0, ys0 * isd, valid)
        tl.store(WYL_OUT + rows * 3 + 1, ys1 * isd, valid)
        tl.store(WYL_OUT + rows * 3 + 2, ys2 * isd, valid)


@triton.jit
def _k4_neumann_reduce(
    G_MASK, WQ, QSELF, WYL, YLSELF, ISH, INV_SQRT_OFF_DEG,
    NEIGHBORS, BLOCK_DEG, Y_BUF,
    R0_OUT, ST, PARTIALS,
    N, NUM_BLOCKS, PADDED: tl.constexpr, W_NEU: tl.constexpr, BM: tl.constexpr,
):
    """Pass 4: Single coalesced 1-hop gather applying H_0 to q (and y_last),
    plus deterministic per-block partial dot products into SoA PARTIALS[slot, pid]."""
    is_cold = tl.load(ST + 8)
    if is_cold > 0.5:
        return

    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N

    hist_len = tl.load(ST + 2).to(tl.int32)
    last_sl = tl.load(ST + 11).to(tl.int32)
    ish = tl.load(ISH + rows, valid, 0.0)
    isd = tl.load(INV_SQRT_OFF_DEG + rows, valid, 0.0)

    sx0 = tl.zeros((BM,), tl.float32)
    sx1 = tl.zeros((BM,), tl.float32)
    sx2 = tl.zeros((BM,), tl.float32)
    sy0 = tl.zeros((BM,), tl.float32)
    sy1 = tl.zeros((BM,), tl.float32)
    sy2 = tl.zeros((BM,), tl.float32)

    if W_NEU > 0.0:
        deg_lim = tl.load(BLOCK_DEG + pid)
        for slot in range(deg_lim):
            nbr = tl.load(NEIGHBORS + slot * PADDED + rows)
            n_ok = nbr < N
            sx0 += tl.load(WQ + nbr * 3 + 0, n_ok, 0.0)
            sx1 += tl.load(WQ + nbr * 3 + 1, n_ok, 0.0)
            sx2 += tl.load(WQ + nbr * 3 + 2, n_ok, 0.0)
            if last_sl >= 0:
                sy0 += tl.load(WYL + nbr * 3 + 0, n_ok, 0.0)
                sy1 += tl.load(WYL + nbr * 3 + 1, n_ok, 0.0)
                sy2 += tl.load(WYL + nbr * 3 + 2, n_ok, 0.0)

    w_isd = W_NEU * isd
    r0x = (tl.load(QSELF + rows * 3 + 0, valid, 0.0) + w_isd * sx0) * ish
    r0y = (tl.load(QSELF + rows * 3 + 1, valid, 0.0) + w_isd * sx1) * ish
    r0z = (tl.load(QSELF + rows * 3 + 2, valid, 0.0) + w_isd * sx2) * ish
    tl.store(R0_OUT + rows * 3 + 0, r0x, valid)
    tl.store(R0_OUT + rows * 3 + 1, r0y, valid)
    tl.store(R0_OUT + rows * 3 + 2, r0z, valid)

    gx = tl.load(G_MASK + rows * 3 + 0, valid, 0.0)
    gy = tl.load(G_MASK + rows * 3 + 1, valid, 0.0)
    gz = tl.load(G_MASK + rows * 3 + 2, valid, 0.0)
    tl.store(PARTIALS + 7 * NUM_BLOCKS + pid, tl.sum(gx * r0x + gy * r0y + gz * r0z, 0))

    stride = PADDED * 3
    if last_sl >= 0:
        hyx = (tl.load(YLSELF + rows * 3 + 0, valid, 0.0) + w_isd * sy0) * ish
        hyy = (tl.load(YLSELF + rows * 3 + 1, valid, 0.0) + w_isd * sy1) * ish
        hyz = (tl.load(YLSELF + rows * 3 + 2, valid, 0.0) + w_isd * sy2) * ish
        lbase = last_sl * stride
        ylx = tl.load(Y_BUF + lbase + rows * 3 + 0, valid, 0.0)
        yly = tl.load(Y_BUF + lbase + rows * 3 + 1, valid, 0.0)
        ylz = tl.load(Y_BUF + lbase + rows * 3 + 2, valid, 0.0)
        tl.store(PARTIALS + 8 * NUM_BLOCKS + pid, tl.sum(ylx * hyx + yly * hyy + ylz * hyz, 0))

    for k in range(MAX_M):
        if k < hist_len:
            sl = tl.load(ST + 16 + k).to(tl.int32)
            base = sl * stride
            ykx = tl.load(Y_BUF + base + rows * 3 + 0, valid, 0.0)
            yky = tl.load(Y_BUF + base + rows * 3 + 1, valid, 0.0)
            ykz = tl.load(Y_BUF + base + rows * 3 + 2, valid, 0.0)
            tl.store(PARTIALS + (34 + sl) * NUM_BLOCKS + pid, tl.sum(ykx * r0x + yky * r0y + ykz * r0z, 0))


@triton.jit
def _k5_scalar_loop2(ST, RED, PARTIALS, NUM_BLOCKS, W_NEU: tl.constexpr):
    """Pass 5 (1 CTA): Parallel bit-deterministic float64 reduction, Rayleigh gamma, Scalar Loop 2, and descent check."""
    is_cold = tl.load(ST + 8)
    if is_cold > 0.5:
        for i in range(RED_SIZE):
            tl.store(RED + i, 0.0)
        return

    update_curv = tl.load(ST + 13)
    if update_curv > 0.5:
        tl.store(ST + 1, 1.0)  # has_h = true

    hist_len = tl.load(ST + 2).to(tl.int32)
    last_sl_r = tl.load(ST + 11).to(tl.int32)
    tl.store(RED + 7, _reduce_sum_row(PARTIALS, 7, NUM_BLOCKS))
    if last_sl_r >= 0:
        tl.store(RED + 8, _reduce_sum_row(PARTIALS, 8, NUM_BLOCKS))
    for k in range(MAX_M):
        if k < hist_len:
            sl = tl.load(ST + 16 + k).to(tl.int32)
            tl.store(RED + 34 + sl, _reduce_sum_row(PARTIALS, 34 + sl, NUM_BLOCKS))

    gain = tl.load(ST + 3)
    kink = tl.load(ST + 14)
    def_g = 1.0 / (1.0 + W_NEU)

    if hist_len > 0:
        last_sl = tl.load(ST + 11).to(tl.int32)
        sy_last = tl.load(ST + 32 + last_sl)
        yHy = tl.maximum(tl.load(RED + 8), 1e-20)
        gamma = tl.minimum(tl.maximum(sy_last / yHy, 0.15), 2.5)
        gain = 0.7 * gain + 0.3 * gamma
        tl.store(ST + 3, gain)
    else:
        gamma = 0.5 * def_g if kink > 0.5 else tl.minimum(gain, 1.3 * def_g)

    tl.store(ST + 10, gamma)

    # Zero c_slot[0..7]
    for sl in range(MAX_M):
        tl.store(ST + 48 + sl, 0.0)

    # Exact Scalar Loop 2 (forward chronological order i = 0 .. hist_len-1)
    for i in range(MAX_M):
        if i < hist_len:
            si = tl.load(ST + 16 + i).to(tl.int32)
            yr = gamma * tl.load(RED + 34 + si)
            for j in range(MAX_M):
                if j < i:
                    sj = tl.load(ST + 16 + j).to(tl.int32)
                    cj = tl.load(ST + 48 + sj)
                    m_ji = tl.load(ST + 64 + sj * MAX_M + si)
                    yr += cj * m_ji
            bi = tl.load(ST + 24 + si) * yr
            ai = tl.load(ST + 40 + si)
            tl.store(ST + 48 + si, ai - bi)

    # Scalar descent check: g . r = gamma * (g . r0) + sum_k c_k * (g . s_k)
    g_dot_r = gamma * tl.load(RED + 7)
    for k in range(MAX_M):
        if k < hist_len:
            sk = tl.load(ST + 16 + k).to(tl.int32)
            g_dot_r += tl.load(ST + 48 + sk) * tl.load(RED + 10 + sk)

    if g_dot_r <= 0.0:
        tl.store(ST + 12, 1.0)
        tl.store(ST + 2, 0.0)   # clear hist_len
    else:
        tl.store(ST + 12, 0.0)

    # Advance step_iter & g_prev_norm
    tl.store(ST + 0, tl.load(ST + 0) + 1.0)
    tl.store(ST + 4, tl.load(ST + 15))

    # Clear RED[0..47] cleanly for next iteration
    for i in range(RED_SIZE):
        tl.store(RED + i, 0.0)


@triton.jit
def _k6_finish(
    G_MASK, R0, ISH, S_BUF, PIN,
    OUT, LAST_G, LAST_P, ST,
    N, PADDED: tl.constexpr, W_NEU: tl.constexpr, MAX_STEP: tl.constexpr, BM: tl.constexpr,
):
    """Pass 6: Final fused AXPY, per-vertex SO(3)-invariant trust-region cap, and history store."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    is_pin = tl.load(PIN + rows, valid, 1) != 0
    free = valid & (~is_pin)

    gx = tl.load(G_MASK + rows * 3 + 0, valid, 0.0)
    gy = tl.load(G_MASK + rows * 3 + 1, valid, 0.0)
    gz = tl.load(G_MASK + rows * 3 + 2, valid, 0.0)

    is_cold = tl.load(ST + 8)
    if is_cold > 1.5:
        ux = tl.zeros((BM,), tl.float32)
        uy = tl.zeros((BM,), tl.float32)
        uz = tl.zeros((BM,), tl.float32)
    elif is_cold > 0.5:
        sc = tl.load(ST + 9)
        ux = sc * gx
        uy = sc * gy
        uz = sc * gz
    else:
        fb = tl.load(ST + 12)
        if fb > 0.5:
            # Safe strictly-descent diagonal fallback (-0.7/(1+w) * g / h)
            ish = tl.load(ISH + rows, valid, 0.0)
            sc = (-0.7 / (1.0 + W_NEU)) * ish * ish
            ux = sc * gx
            uy = sc * gy
            uz = sc * gz
        else:
            ng = -tl.load(ST + 10)
            ux = ng * tl.load(R0 + rows * 3 + 0, valid, 0.0)
            uy = ng * tl.load(R0 + rows * 3 + 1, valid, 0.0)
            uz = ng * tl.load(R0 + rows * 3 + 2, valid, 0.0)
            hist_len = tl.load(ST + 2).to(tl.int32)
            stride = PADDED * 3
            for k in range(MAX_M):
                if k < hist_len:
                    sl = tl.load(ST + 16 + k).to(tl.int32)
                    nc = -tl.load(ST + 48 + sl)
                    base = sl * stride
                    ux += nc * tl.load(S_BUF + base + rows * 3 + 0, valid, 0.0)
                    uy += nc * tl.load(S_BUF + base + rows * 3 + 1, valid, 0.0)
                    uz += nc * tl.load(S_BUF + base + rows * 3 + 2, valid, 0.0)

    # SO(3)-invariant per-vertex trust-region cap
    if MAX_STEP > 0.0:
        un = tl.sqrt(ux * ux + uy * uy + uz * uz)
        sc_cap = tl.where(un > MAX_STEP, MAX_STEP / tl.maximum(un, 1e-12), 1.0)
        ux *= sc_cap
        uy *= sc_cap
        uz *= sc_cap

    ux = tl.where(free, ux, 0.0)
    uy = tl.where(free, uy, 0.0)
    uz = tl.where(free, uz, 0.0)

    tl.store(OUT + rows * 3 + 0, ux, valid)
    tl.store(OUT + rows * 3 + 1, uy, valid)
    tl.store(OUT + rows * 3 + 2, uz, valid)
    tl.store(LAST_G + rows * 3 + 0, gx, valid)
    tl.store(LAST_G + rows * 3 + 1, gy, valid)
    tl.store(LAST_G + rows * 3 + 2, gz, valid)
    tl.store(LAST_P + rows * 3 + 0, ux, valid)
    tl.store(LAST_P + rows * 3 + 1, uy, valid)
    tl.store(LAST_P + rows * 3 + 2, uz, valid)


@triton.jit
def _k_begin_step(ST, RED):
    """Single-thread GPU-side begin_step (CUDA-Graph capturable!)."""
    tl.store(ST + 0, 0.0)  # step_iter = 0
    tl.store(ST + 2, 0.0)  # hist_len = 0
    tl.store(ST + 4, 0.0)  # g_prev_norm = 0
    for i in range(RED_SIZE):
        tl.store(RED + i, 0.0)


@triton.jit
def _k_clamp_history(ST, MEM_M):
    """Clear L-BFGS history if current hist_len exceeds new memory_m."""
    hist_len = tl.load(ST + 2).to(tl.int32)
    if hist_len > MEM_M:
        tl.store(ST + 2, 0.0)


class LimbaTriton:
    """Zero-host-sync, CUDA-Graph-ready Fused Triton GPU Optimizer."""

    def __init__(
        self,
        num_vertices: int,
        row_ptr: torch.Tensor,
        neighbors: torch.Tensor,
        pinned: torch.Tensor | None = None,
        config: LimbaConfig | None = None,
    ):
        self.n = int(num_vertices)
        self.cfg = (config or LimbaConfig()).sanitized()
        device = row_ptr.device
        self.device = device
        self.bm = 128 if self.n >= 2048 else 64
        self.padded = triton.cdiv(self.n, self.bm) * self.bm

        # Build clean, validated, symmetric off-diagonal SoA neighbor table (degree, padded)
        rp, nb = build_off_diag_csr(self.n, row_ptr, neighbors)
        counts = (rp[1:] - rp[:-1]).to(torch.int32)
        max_deg = max(int(counts.max().item()) if self.n > 0 else 0, 1)

        self.neighbors = torch.full((max_deg, self.padded), self.n, dtype=torch.int32, device=device)
        if nb.numel() > 0:
            rows = torch.repeat_interleave(torch.arange(self.n, device=device, dtype=torch.int64), counts.long())
            slots = torch.arange(len(rows), device=device, dtype=torch.int64) - rp[rows]
            self.neighbors[slots, rows] = nb.to(torch.int32)

        pad_counts = torch.zeros(self.padded, dtype=torch.int32, device=device)
        pad_counts[:self.n] = counts
        self.block_deg = pad_counts.view(-1, self.bm).amax(dim=1).contiguous()

        off_f = counts.float()
        self.inv_deg_self = torch.ones(self.padded, dtype=torch.float32, device=device)
        self.inv_deg_self[:self.n] = 1.0 / (off_f + 1.0)
        self.inv_sqrt_off_deg = torch.zeros(self.padded, dtype=torch.float32, device=device)
        self.inv_sqrt_off_deg[:self.n] = torch.where(off_f > 0, off_f.clamp_min(1.0).rsqrt(), torch.zeros_like(off_f))

        self.pinned = torch.ones(self.padded, dtype=torch.uint8, device=device)
        if pinned is None:
            self.pinned[:self.n] = 0
        else:
            self.pinned[:self.n] = pinned.to(device=device, dtype=torch.uint8)

        # Persistent & scratch buffers (zero allocations in hot loop!)
        self.h = torch.ones(self.padded, dtype=torch.float32, device=device)
        self.ish = torch.ones(self.padded, dtype=torch.float32, device=device)
        self.den2 = torch.zeros(self.padded, dtype=torch.float32, device=device)
        self.y2 = torch.zeros(self.padded, dtype=torch.float32, device=device)

        self.s_buf = torch.zeros((_MAX_M, self.padded, 3), dtype=torch.float32, device=device)
        self.y_buf = torch.zeros((_MAX_M, self.padded, 3), dtype=torch.float32, device=device)

        self.g_mask = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.u_mask = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.y_cur = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.last_g = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.last_p = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.wq = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.qself = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.wyl = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.ylself = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.r0 = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)
        self.out = torch.zeros((self.padded, 3), dtype=torch.float32, device=device)

        self.st = torch.zeros(_ST_SIZE, dtype=torch.float32, device=device)
        self.red = torch.zeros(_RED_SIZE, dtype=torch.float32, device=device)
        self.num_blocks = triton.cdiv(self.n, self.bm)
        # SoA layout (_RED_SIZE, num_blocks) for coalesced parallel CTA reductions
        self.partials = torch.zeros((_RED_SIZE, self.num_blocks), dtype=torch.float32, device=device)
        self.reset_all()

    @classmethod
    def from_edges(
        cls,
        num_vertices: int,
        edges,
        pinned_mask=None,
        config: LimbaConfig | None = None,
        device: str | torch.device = "cuda",
    ) -> "LimbaTriton":
        """Build a LimbaTriton optimizer directly from an undirected (E, 2) edge list."""
        n = int(num_vertices)
        e_t = torch.as_tensor(edges, dtype=torch.int64, device="cpu").reshape(-1, 2)
        adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in e_t.tolist():
            if 0 <= u < n and 0 <= v < n and u != v:
                adj[u].append(v)
                adj[v].append(u)
        row_ptr = [0]
        neighbors: list[int] = []
        for i in range(n):
            nb = sorted(set(adj[i]))
            neighbors.extend(nb)
            row_ptr.append(len(neighbors))
        rp_t = torch.tensor(row_ptr, dtype=torch.int32, device=device)
        nb_t = torch.tensor(neighbors, dtype=torch.int32, device=device)
        pin_t = None if pinned_mask is None else torch.as_tensor(pinned_mask, dtype=torch.uint8, device=device)
        return cls(n, rp_t, nb_t, pinned=pin_t, config=config)

    def set_pinned(self, pinned: torch.Tensor | None):
        """Update pinned vertex mask dynamically and clear L-BFGS history."""
        if pinned is None:
            self.pinned[:self.n].zero_()
        else:
            self.pinned[:self.n].copy_(pinned.to(device=self.device, dtype=torch.uint8))
        self.begin_step()

    def set_config(self, config: LimbaConfig | None):
        """Update optimizer config dynamically (sanitized to valid bounds)."""
        prev_m = self.cfg.memory_m
        self.cfg = (config or LimbaConfig()).sanitized()
        if self.cfg.memory_m < prev_m:
            _k_clamp_history[(1,)](self.st, self.cfg.memory_m, num_warps=1)

    def reset_all(self):
        self.h.fill_(1.0)
        self.last_g.zero_()
        self.last_p.zero_()
        self.st.zero_()
        self.st[3] = 1.0 / (1.0 + self.cfg.neumann_w)  # initial gain
        self.red.zero_()

    def begin_step(self):
        _k_begin_step[(1,)](self.st, self.red, num_warps=1)

    def iterate(self, grad: torch.Tensor, actual_prev_delta: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        """Execute one fused Limba iteration on GPU with zero host syncs.

        If `out` is provided, writes in-place into `out` with zero allocations (recommended for
        CUDA Graphs and hot loops) and returns `out[:num_vertices]`.
        If `out` is None, returns a newly allocated `(num_vertices, 3)` tensor so subsequent
        calls never overwrite earlier results.
        """
        grid = (self.num_blocks,)
        use_u = actual_prev_delta is not None
        u_in = actual_prev_delta.contiguous() if use_u else self.last_p
        g_in = grad.contiguous()
        if out is not None:
            if not out.is_contiguous() or out.ndim != 2 or out.shape[0] < self.n or out.shape[1] != 3:
                raise ValueError(f"out must be contiguous with shape (>={self.n}, 3), got {tuple(out.shape)}")
            out_buf = out
        else:
            out_buf = self.out

        _k1_prep_curv_reduce[grid](
            g_in, u_in, self.last_g, self.last_p, self.pinned,
            self.neighbors, self.block_deg, self.inv_deg_self,
            self.s_buf, self.y_buf,
            self.g_mask, self.u_mask, self.y_cur, self.den2, self.y2,
            self.st, self.partials,
            self.n, self.num_blocks, self.padded, use_u, self.cfg.c_strain, self.bm, num_warps=4,
        )
        _k2_scalar_loop1[(1,)](
            self.st, self.red, self.partials, self.num_blocks, self.n,
            self.cfg.memory_m, self.cfg.neumann_w, self.cfg.lm_damp,
            self.cfg.cos_min, self.cfg.kink_thresh,
            self.cfg.max_step, self.cfg.initial_scale, num_warps=4,
        )
        _k3_curv_and_whiten[grid](
            self.g_mask, self.u_mask, self.y_cur, self.den2, self.y2, self.pinned, self.inv_sqrt_off_deg,
            self.h, self.s_buf, self.y_buf,
            self.wq, self.qself, self.wyl, self.ylself, self.ish,
            self.st, self.n, self.padded,
            self.cfg.eta_up, self.cfg.eta_down, self.cfg.spike_snap, self.bm, num_warps=4,
        )
        _k4_neumann_reduce[grid](
            self.g_mask, self.wq, self.qself, self.wyl, self.ylself, self.ish, self.inv_sqrt_off_deg,
            self.neighbors, self.block_deg, self.y_buf,
            self.r0, self.st, self.partials,
            self.n, self.num_blocks, self.padded, self.cfg.neumann_w, self.bm, num_warps=4,
        )
        _k5_scalar_loop2[(1,)](self.st, self.red, self.partials, self.num_blocks, self.cfg.neumann_w, num_warps=4)
        _k6_finish[grid](
            self.g_mask, self.r0, self.ish, self.s_buf, self.pinned,
            out_buf, self.last_g, self.last_p, self.st,
            self.n, self.padded, self.cfg.neumann_w, self.cfg.max_step, self.bm, num_warps=4,
        )
        return out_buf[:self.n] if out is not None else out_buf[:self.n].clone()
