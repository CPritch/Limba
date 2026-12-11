/*
 * Limba — Standalone Fused CUDA C++17 Implementation (Zero PyTorch Dependency)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Implements the exact 6-kernel zero-host-sync Scalar-Loop Compact L-BFGS pipeline
 * (Byrd-Nocedal-Schnabel 1994) with Whitened Symmetric Neumann H_0 and strain-inclusive
 * log-EMA curvature, matching src/limba_cpu.cpp and backends/triton/limba_triton.py.
 */

#include "limba_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr int kMaxM    = 6;
constexpr int kRedSize = 36;
constexpr int kStSize  = 96;
constexpr int kBlock   = 128;

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    }
    return v;
}

__global__ void k_begin_step(float* st, float* red) {
    if (threadIdx.x == 0) {
        st[0] = 0.0f; // step_iter
        st[2] = 0.0f; // hist_len
        st[4] = 0.0f; // g_prev_norm
    }
    if (threadIdx.x < kRedSize) red[threadIdx.x] = 0.0f;
}

__global__ void k1_prep_curv_reduce(
    const float* __restrict__ g_in,
    const float* __restrict__ u_src,
    const float* __restrict__ last_g,
    const uint8_t* __restrict__ pin,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ neighbors,
    const float* __restrict__ inv_deg_self,
    const float* __restrict__ s_buf,
    const float* __restrict__ y_buf,
    float* __restrict__ g_out,
    float* __restrict__ u_out,
    float* __restrict__ y_out,
    float* __restrict__ den2_out,
    float* __restrict__ y2_out,
    const float* __restrict__ st,
    float* __restrict__ partials,
    int32_t n,
    float c_strain
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (i < n);
    const bool free_v = valid && (pin[i] == 0);
    float* b_part = partials + static_cast<size_t>(blockIdx.x) * kRedSize;

    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (free_v) {
        gx = g_in[3 * i + 0];
        gy = g_in[3 * i + 1];
        gz = g_in[3 * i + 2];
    }
    if (valid) {
        g_out[3 * i + 0] = gx;
        g_out[3 * i + 1] = gy;
        g_out[3 * i + 2] = gz;
    }

    const float gn2 = gx * gx + gy * gy + gz * gz;
    const float b_gn2 = block_reduce_sum(gn2);
    const float b_gmax = block_reduce_max(gn2);
    if (threadIdx.x == 0) {
        b_part[0] = b_gn2;
        b_part[1] = b_gmax;
    }

    if (st[0] <= 0.5f) return;

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float yx = 0.0f, yy = 0.0f, yz = 0.0f;
    if (free_v) {
        ux = u_src[3 * i + 0];
        uy = u_src[3 * i + 1];
        uz = u_src[3 * i + 2];
        yx = gx - last_g[3 * i + 0];
        yy = gy - last_g[3 * i + 1];
        yz = gz - last_g[3 * i + 2];
    }
    if (valid) {
        u_out[3 * i + 0] = ux; u_out[3 * i + 1] = uy; u_out[3 * i + 2] = uz;
        y_out[3 * i + 0] = yx; y_out[3 * i + 1] = yy; y_out[3 * i + 2] = yz;
    }

    const float u2 = ux * ux + uy * uy + uz * uz;
    const float y2 = yx * yx + yy * yy + yz * yz;
    const float sy = ux * yx + uy * yy + uz * yz;
    const float ug = ux * gx + uy * gy + uz * gz;

    float den2 = u2;
    if (free_v && c_strain > 0.0f) {
        float sx = ux, sy_n = uy, sz = uz, su2 = u2;
        const int beg = row_ptr[i], end = row_ptr[i + 1];
        for (int e = beg; e < end; ++e) {
            const int j = neighbors[e];
            if (pin[j] == 0) {
                const float nux = u_src[3 * j + 0];
                const float nuy = u_src[3 * j + 1];
                const float nuz = u_src[3 * j + 2];
                sx += nux; sy_n += nuy; sz += nuz;
                su2 += nux * nux + nuy * nuy + nuz * nuz;
            }
        }
        const float id = inv_deg_self[i];
        const float strain2 = fmaxf(u2 - 2.0f * (ux * sx * id + uy * sy_n * id + uz * sz * id) + su2 * id, 0.0f);
        den2 = u2 + c_strain * strain2;
    }
    if (valid) {
        den2_out[i] = den2;
        y2_out[i] = y2;
    }

    const float r_u2   = block_reduce_sum(u2);
    const float r_y2   = block_reduce_sum(y2);
    const float r_sy   = block_reduce_sum(sy);
    const float r_ug   = block_reduce_sum(ug);
    const float r_den2 = block_reduce_sum(den2);
    if (threadIdx.x == 0) {
        b_part[2] = r_u2;
        b_part[3] = r_y2;
        b_part[4] = r_sy;
        b_part[5] = r_den2;
        b_part[6] = r_y2;
        b_part[34] = r_ug;
    }

    const int hist_len = static_cast<int>(st[2]);
    const size_t stride = static_cast<size_t>(n) * 3u;
    for (int k = 0; k < hist_len; ++k) {
        const int sl = static_cast<int>(st[16 + k]);
        const float* sk = s_buf + static_cast<size_t>(sl) * stride;
        const float* yk = y_buf + static_cast<size_t>(sl) * stride;
        float d_sg = 0.0f, d_sy = 0.0f, d_uy = 0.0f;
        if (valid) {
            d_sg = sk[3 * i + 0] * gx + sk[3 * i + 1] * gy + sk[3 * i + 2] * gz;
            d_sy = sk[3 * i + 0] * yx + sk[3 * i + 1] * yy + sk[3 * i + 2] * yz;
            d_uy = ux * yk[3 * i + 0] + uy * yk[3 * i + 1] + uz * yk[3 * i + 2];
        }
        const float b_sg = block_reduce_sum(d_sg);
        const float b_sy = block_reduce_sum(d_sy);
        const float b_uy = block_reduce_sum(d_uy);
        if (threadIdx.x == 0) {
            b_part[10 + sl] = b_sg;
            b_part[16 + sl] = b_sy;
            b_part[22 + sl] = b_uy;
        }
    }
}

__global__ void k2_scalar_loop1(
    float* st, float* red, const float* __restrict__ partials, int32_t num_blocks, int32_t n,
    int32_t mem_m, float lm_damp, float cos_min, float kink_thresh,
    float max_step, float init_scale
) {
    if (threadIdx.x != 0) return;

    const float step_iter = st[0];
    const float has_h = st[1];
    int hist_len = static_cast<int>(st[2]);
    const float g_prev_norm = st[4];

    // Deterministic double-precision reduction across blocks in strict ascending order (zero atomics!)
    double acc0 = 0.0;
    float max1 = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const float* bp = partials + static_cast<size_t>(b) * kRedSize;
        acc0 += static_cast<double>(bp[0]);
        if (bp[1] > max1) max1 = bp[1];
    }
    red[0] = static_cast<float>(acc0);
    red[1] = max1;

    if (step_iter > 0.5f) {
        double a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0, a34 = 0.0;
        for (int b = 0; b < num_blocks; ++b) {
            const float* bp = partials + static_cast<size_t>(b) * kRedSize;
            a2 += static_cast<double>(bp[2]);
            a3 += static_cast<double>(bp[3]);
            a4 += static_cast<double>(bp[4]);
            a5 += static_cast<double>(bp[5]);
            a6 += static_cast<double>(bp[6]);
            a34 += static_cast<double>(bp[34]);
        }
        red[2] = static_cast<float>(a2);
        red[3] = static_cast<float>(a3);
        red[4] = static_cast<float>(a4);
        red[5] = static_cast<float>(a5);
        red[6] = static_cast<float>(a6);
        red[34] = static_cast<float>(a34);

        for (int k = 0; k < hist_len; ++k) {
            const int sl = static_cast<int>(st[16 + k]);
            double asg = 0.0, asy = 0.0, auy = 0.0;
            for (int b = 0; b < num_blocks; ++b) {
                const float* bp = partials + static_cast<size_t>(b) * kRedSize;
                asg += static_cast<double>(bp[10 + sl]);
                asy += static_cast<double>(bp[16 + sl]);
                auy += static_cast<double>(bp[22 + sl]);
            }
            red[10 + sl] = static_cast<float>(asg);
            red[16 + sl] = static_cast<float>(asy);
            red[22 + sl] = static_cast<float>(auy);
        }
    }

    const float g_norm = sqrtf(fmaxf(red[0], 0.0f));
    const float g_vmax = sqrtf(fmaxf(red[1], 0.0f));
    st[15] = g_norm;

    if (g_norm < 1e-20f) {
        st[8] = 2.0f; st[5] = -1.0f; st[13] = 0.0f;
        st[0] = step_iter + 1.0f; st[4] = 0.0f;
        return;
    }
    if (step_iter < 0.5f && has_h < 0.5f) {
        float sc = -init_scale / (g_vmax + 1e-12f);
        if (max_step > 0.0f && fabsf(sc) * g_vmax > max_step) sc = -max_step / (g_vmax + 1e-12f);
        st[8] = 1.0f; st[9] = sc; st[5] = -1.0f; st[13] = 0.0f;
        st[0] = step_iter + 1.0f; st[4] = g_norm;
        return;
    }

    st[8] = 0.0f;
    int write_slot = -1;
    float kink = 0.0f;
    float update_curv = 0.0f;
    for (int sl = 0; sl < kMaxM; ++sl) st[34 + sl] = 0.0f;

    if (step_iter > 0.5f) {
        const float u_norm = sqrtf(fmaxf(red[2], 0.0f));
        const float y_norm = sqrtf(fmaxf(red[3], 0.0f));
        const float sy = red[4];
        const float sum_den2 = red[5];
        const float sum_y2 = red[6];

        if (u_norm > 1e-20f) {
            update_curv = 1.0f;
            const float mean_den2 = sum_den2 / fmaxf(static_cast<float>(n), 1.0f);
            st[6] = 1e-14f * fmaxf(mean_den2, 1e-22f);
            st[7] = fminf(fmaxf(sqrtf(sum_y2 / fmaxf(sum_den2, 1e-30f)), 1e-4f), 1e10f);
        }

        if (g_prev_norm > 0.0f && g_norm > kink_thresh * g_prev_norm) {
            kink = 1.0f;
            hist_len = 0;
        } else {
            const float un_yn = u_norm * y_norm;
            if (sy > cos_min * un_yn && un_yn > 1e-24f) {
                int new_slot = 0;
                if (hist_len < mem_m) {
                    new_slot = hist_len;
                    st[16 + hist_len] = static_cast<float>(new_slot);
                    ++hist_len;
                } else {
                    new_slot = static_cast<int>(st[16]);
                    for (int k = 0; k < mem_m - 1; ++k) st[16 + k] = st[16 + k + 1];
                    st[16 + mem_m - 1] = static_cast<float>(new_slot);
                }
                write_slot = new_slot;
                st[22 + new_slot] = 1.0f / (sy + lm_damp * un_yn + 1e-12f);
                st[28 + new_slot] = sy;
                red[10 + new_slot] = red[34]; // u . g

                st[48 + new_slot * 6 + new_slot] = sy;
                for (int k = 0; k < hist_len - 1; ++k) {
                    const int os = static_cast<int>(st[16 + k]);
                    st[48 + os * 6 + new_slot] = red[16 + os];
                    st[48 + new_slot * 6 + os] = red[22 + os];
                }
            } else {
                hist_len = 0;
            }
        }
    }

    st[2] = static_cast<float>(hist_len);
    st[5] = static_cast<float>(write_slot);
    st[13] = update_curv;
    st[14] = kink;
    st[11] = (hist_len > 0) ? st[16 + hist_len - 1] : -1.0f;

    // Exact Scalar Loop 1
    for (int i = hist_len - 1; i >= 0; --i) {
        const int si = static_cast<int>(st[16 + i]);
        float sq = red[10 + si];
        for (int j = i + 1; j < hist_len; ++j) {
            const int sj = static_cast<int>(st[16 + j]);
            sq -= st[34 + sj] * st[48 + si * 6 + sj];
        }
        st[34 + si] = st[22 + si] * sq;
    }

    red[7] = 0.0f; red[8] = 0.0f; red[9] = 0.0f;
    for (int sl = 0; sl < kMaxM; ++sl) red[28 + sl] = 0.0f;
}

__global__ void k3_curv_and_whiten(
    const float* __restrict__ g_mask,
    const float* __restrict__ u_mask,
    const float* __restrict__ y_cur,
    const float* __restrict__ den2,
    const float* __restrict__ y2,
    const uint8_t* __restrict__ pin,
    const float* __restrict__ inv_sqrt_off_deg,
    float* __restrict__ h_buf,
    float* __restrict__ s_buf,
    float* __restrict__ y_buf,
    float* __restrict__ wq_out,
    float* __restrict__ qself_out,
    float* __restrict__ wyl_out,
    float* __restrict__ ylself_out,
    float* __restrict__ ish_out,
    const float* __restrict__ st,
    int32_t n,
    float eta_up, float eta_down, float spike_snap
) {
    if (st[8] > 0.5f) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool free_v = (pin[i] == 0);

    float hi = h_buf[i];
    if (st[13] > 0.5f) {
        const float d2 = den2[i], yv2 = y2[i];
        const bool ok = (d2 > st[6]) && (yv2 > 1e-28f);
        const float h_obs = fminf(fmaxf(sqrtf(yv2 / fmaxf(d2, 1e-30f)), 1e-4f), 1e10f);
        if (st[1] < 0.5f) {
            hi = ok ? h_obs : st[7];
        } else if (ok) {
            const float eta = (h_obs > hi) ? eta_up : eta_down;
            float h_new = expf((1.0f - eta) * logf(fmaxf(hi, 1e-10f)) + eta * logf(fmaxf(h_obs, 1e-10f)));
            if (spike_snap > 0.0f && h_obs > spike_snap * h_new) h_new = h_obs;
            hi = h_new;
        }
        h_buf[i] = hi;
    }

    const float ish = free_v ? rsqrtf(fmaxf(hi, 1e-8f)) : 0.0f;
    ish_out[i] = ish;

    const size_t stride = static_cast<size_t>(n) * 3u;
    const int write_slot = static_cast<int>(st[5]);
    if (write_slot >= 0) {
        float* s_dst = s_buf + static_cast<size_t>(write_slot) * stride;
        float* y_dst = y_buf + static_cast<size_t>(write_slot) * stride;
        s_dst[3 * i + 0] = u_mask[3 * i + 0]; s_dst[3 * i + 1] = u_mask[3 * i + 1]; s_dst[3 * i + 2] = u_mask[3 * i + 2];
        y_dst[3 * i + 0] = y_cur[3 * i + 0];  y_dst[3 * i + 1] = y_cur[3 * i + 1];  y_dst[3 * i + 2] = y_cur[3 * i + 2];
    }

    float qx = g_mask[3 * i + 0], qy = g_mask[3 * i + 1], qz = g_mask[3 * i + 2];
    const int hist_len = static_cast<int>(st[2]);
    for (int k = 0; k < hist_len; ++k) {
        const int sl = static_cast<int>(st[16 + k]);
        const float ak = st[34 + sl];
        const float* yk = y_buf + static_cast<size_t>(sl) * stride;
        qx -= ak * yk[3 * i + 0];
        qy -= ak * yk[3 * i + 1];
        qz -= ak * yk[3 * i + 2];
    }

    const float isd = inv_sqrt_off_deg[i];
    qself_out[3 * i + 0] = qx * ish; qself_out[3 * i + 1] = qy * ish; qself_out[3 * i + 2] = qz * ish;
    wq_out[3 * i + 0] = qx * ish * isd; wq_out[3 * i + 1] = qy * ish * isd; wq_out[3 * i + 2] = qz * ish * isd;

    const int last_sl = static_cast<int>(st[11]);
    if (last_sl >= 0) {
        const float* yl = y_buf + static_cast<size_t>(last_sl) * stride;
        const float ylx = yl[3 * i + 0], yly = yl[3 * i + 1], ylz = yl[3 * i + 2];
        ylself_out[3 * i + 0] = ylx * ish; ylself_out[3 * i + 1] = yly * ish; ylself_out[3 * i + 2] = ylz * ish;
        wyl_out[3 * i + 0] = ylx * ish * isd; wyl_out[3 * i + 1] = yly * ish * isd; wyl_out[3 * i + 2] = ylz * ish * isd;
    }
}

__global__ void k4_neumann_reduce(
    const float* __restrict__ g_mask,
    const float* __restrict__ wq,
    const float* __restrict__ qself,
    const float* __restrict__ wyl,
    const float* __restrict__ ylself,
    const float* __restrict__ ish_buf,
    const float* __restrict__ inv_sqrt_off_deg,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ neighbors,
    const float* __restrict__ y_buf,
    float* __restrict__ r0_out,
    const float* __restrict__ st,
    float* __restrict__ partials,
    int32_t n,
    float w_neu
) {
    if (st[8] > 0.5f) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (i < n);
    const int hist_len = static_cast<int>(st[2]);
    const int last_sl  = static_cast<int>(st[11]);

    float r0x = 0.0f, r0y = 0.0f, r0z = 0.0f;
    float hyx = 0.0f, hyy = 0.0f, hyz = 0.0f;

    if (valid) {
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f;
        float sy0 = 0.0f, sy1 = 0.0f, sy2 = 0.0f;
        if (w_neu > 0.0f) {
            const int beg = row_ptr[i], end = row_ptr[i + 1];
            for (int e = beg; e < end; ++e) {
                const int j = neighbors[e];
                sx0 += wq[3 * j + 0]; sx1 += wq[3 * j + 1]; sx2 += wq[3 * j + 2];
                if (last_sl >= 0) {
                    sy0 += wyl[3 * j + 0]; sy1 += wyl[3 * j + 1]; sy2 += wyl[3 * j + 2];
                }
            }
        }
        const float ish = ish_buf[i];
        const float w_isd = w_neu * inv_sqrt_off_deg[i];
        r0x = (qself[3 * i + 0] + w_isd * sx0) * ish;
        r0y = (qself[3 * i + 1] + w_isd * sx1) * ish;
        r0z = (qself[3 * i + 2] + w_isd * sx2) * ish;
        r0_out[3 * i + 0] = r0x; r0_out[3 * i + 1] = r0y; r0_out[3 * i + 2] = r0z;
        if (last_sl >= 0) {
            hyx = (ylself[3 * i + 0] + w_isd * sy0) * ish;
            hyy = (ylself[3 * i + 1] + w_isd * sy1) * ish;
            hyz = (ylself[3 * i + 2] + w_isd * sy2) * ish;
        }
    }

    float* b_part = partials + static_cast<size_t>(blockIdx.x) * kRedSize;
    const float gr = valid ? (g_mask[3 * i + 0] * r0x + g_mask[3 * i + 1] * r0y + g_mask[3 * i + 2] * r0z) : 0.0f;
    const float b_gr = block_reduce_sum(gr);
    if (threadIdx.x == 0) b_part[7] = b_gr;

    const size_t stride = static_cast<size_t>(n) * 3u;
    if (last_sl >= 0) {
        const float* yl = y_buf + static_cast<size_t>(last_sl) * stride;
        const float yhy = valid ? (yl[3 * i + 0] * hyx + yl[3 * i + 1] * hyy + yl[3 * i + 2] * hyz) : 0.0f;
        const float b_yhy = block_reduce_sum(yhy);
        if (threadIdx.x == 0) b_part[8] = b_yhy;
    }

    for (int k = 0; k < hist_len; ++k) {
        const int sl = static_cast<int>(st[16 + k]);
        const float* yk = y_buf + static_cast<size_t>(sl) * stride;
        const float yr = valid ? (yk[3 * i + 0] * r0x + yk[3 * i + 1] * r0y + yk[3 * i + 2] * r0z) : 0.0f;
        const float b_yr = block_reduce_sum(yr);
        if (threadIdx.x == 0) b_part[28 + sl] = b_yr;
    }
}

__global__ void k5_scalar_loop2(float* st, float* red, const float* __restrict__ partials, int32_t num_blocks, float w_neu) {
    if (threadIdx.x != 0) return;
    if (st[8] > 0.5f) {
        for (int i = 0; i < kRedSize; ++i) red[i] = 0.0f;
        return;
    }
    if (st[13] > 0.5f) st[1] = 1.0f;

    const int hist_len = static_cast<int>(st[2]);
    const int last_sl_r = static_cast<int>(st[11]);

    // Deterministic double-precision reduction across blocks in ascending order (zero atomics!)
    double a7 = 0.0, a8 = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        const float* bp = partials + static_cast<size_t>(b) * kRedSize;
        a7 += static_cast<double>(bp[7]);
        if (last_sl_r >= 0) a8 += static_cast<double>(bp[8]);
    }
    red[7] = static_cast<float>(a7);
    if (last_sl_r >= 0) red[8] = static_cast<float>(a8);
    for (int k = 0; k < hist_len; ++k) {
        const int sl = static_cast<int>(st[16 + k]);
        double ayr = 0.0;
        for (int b = 0; b < num_blocks; ++b) {
            ayr += static_cast<double>(partials[static_cast<size_t>(b) * kRedSize + 28 + sl]);
        }
        red[28 + sl] = static_cast<float>(ayr);
    }
    float gain = st[3];
    const float def_g = 1.0f / (1.0f + w_neu);
    float gamma = def_g;
    if (hist_len > 0) {
        const int last_sl = static_cast<int>(st[11]);
        gamma = fminf(fmaxf(st[28 + last_sl] / fmaxf(red[8], 1e-20f), 0.15f), 2.5f);
        gain = 0.7f * gain + 0.3f * gamma;
        st[3] = gain;
    } else {
        gamma = (st[14] > 0.5f) ? (0.5f * def_g) : fminf(gain, 1.3f * def_g);
    }
    st[10] = gamma;

    for (int sl = 0; sl < kMaxM; ++sl) st[40 + sl] = 0.0f;
    for (int i = 0; i < hist_len; ++i) {
        const int si = static_cast<int>(st[16 + i]);
        float yr = gamma * red[28 + si];
        for (int j = 0; j < i; ++j) {
            const int sj = static_cast<int>(st[16 + j]);
            yr += st[40 + sj] * st[48 + sj * 6 + si];
        }
        st[40 + si] = st[34 + si] - st[22 + si] * yr;
    }

    float g_dot_r = gamma * red[7];
    for (int k = 0; k < hist_len; ++k) {
        const int sk = static_cast<int>(st[16 + k]);
        g_dot_r += st[40 + sk] * red[10 + sk];
    }
    if (g_dot_r <= 0.0f) {
        st[12] = 1.0f;
        st[2] = 0.0f;
    } else {
        st[12] = 0.0f;
    }

    st[0] += 1.0f;
    st[4] = st[15];
    for (int i = 0; i < kRedSize; ++i) red[i] = 0.0f;
}

__global__ void k6_finish(
    const float* __restrict__ g_mask,
    const float* __restrict__ r0,
    const float* __restrict__ ish_buf,
    const float* __restrict__ s_buf,
    const uint8_t* __restrict__ pin,
    float* __restrict__ out,
    float* __restrict__ last_g,
    float* __restrict__ last_p,
    const float* __restrict__ st,
    int32_t n, float w_neu, float max_step
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool free_v = (pin[i] == 0);
    const float gx = g_mask[3 * i + 0], gy = g_mask[3 * i + 1], gz = g_mask[3 * i + 2];

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (st[8] > 1.5f) {
        ux = uy = uz = 0.0f;
    } else if (st[8] > 0.5f) {
        const float sc = st[9];
        ux = sc * gx; uy = sc * gy; uz = sc * gz;
    } else if (st[12] > 0.5f) {
        const float ish = ish_buf[i];
        const float sc = (-0.7f / (1.0f + w_neu)) * ish * ish;
        ux = sc * gx; uy = sc * gy; uz = sc * gz;
    } else {
        const float ng = -st[10];
        ux = ng * r0[3 * i + 0]; uy = ng * r0[3 * i + 1]; uz = ng * r0[3 * i + 2];
        const int hist_len = static_cast<int>(st[2]);
        const size_t stride = static_cast<size_t>(n) * 3u;
        for (int k = 0; k < hist_len; ++k) {
            const int sl = static_cast<int>(st[16 + k]);
            const float nc = -st[40 + sl];
            const float* sk = s_buf + static_cast<size_t>(sl) * stride;
            ux += nc * sk[3 * i + 0]; uy += nc * sk[3 * i + 1]; uz += nc * sk[3 * i + 2];
        }
    }

    if (max_step > 0.0f) {
        const float un = sqrtf(ux * ux + uy * uy + uz * uz);
        if (un > max_step) {
            const float sc = max_step / un;
            ux *= sc; uy *= sc; uz *= sc;
        }
    }
    if (!free_v) { ux = uy = uz = 0.0f; }

    out[3 * i + 0] = ux;    out[3 * i + 1] = uy;    out[3 * i + 2] = uz;
    last_g[3 * i + 0] = gx; last_g[3 * i + 1] = gy; last_g[3 * i + 2] = gz;
    last_p[3 * i + 0] = ux; last_p[3 * i + 1] = uy; last_p[3 * i + 2] = uz;
}

} // namespace

struct LimbaCudaContext {
    int32_t n = 0;
    LimbaConfig cfg{};

    int32_t* d_row_ptr = nullptr;
    int32_t* d_neighbors = nullptr;
    uint8_t* d_pin = nullptr;
    float*   d_inv_deg_self = nullptr;
    float*   d_inv_sqrt_off_deg = nullptr;

    float* d_h = nullptr;
    float* d_ish = nullptr;
    float* d_den2 = nullptr;
    float* d_y2 = nullptr;
    float* d_s_buf = nullptr;
    float* d_y_buf = nullptr;
    float* d_g_mask = nullptr;
    float* d_u_mask = nullptr;
    float* d_y_cur = nullptr;
    float* d_last_g = nullptr;
    float* d_last_p = nullptr;
    float* d_wq = nullptr;
    float* d_qself = nullptr;
    float* d_wyl = nullptr;
    float* d_ylself = nullptr;
    float* d_r0 = nullptr;
    float* d_st = nullptr;
    float* d_red = nullptr;
    float* d_partials = nullptr;
    int32_t num_blocks = 1;
};

extern "C" {

LimbaCudaContext* limba_cuda_create_from_csr(
    int32_t            num_vertices,
    const int32_t*     row_ptr_host,
    const int32_t*     neighbors_host,
    const uint8_t*     pinned_mask_host,
    const LimbaConfig* cfg
) {
    if (num_vertices <= 0 || !row_ptr_host) return nullptr;
    auto* ctx = new LimbaCudaContext();
    ctx->n = num_vertices;
    ctx->cfg = cfg ? *cfg : limba_default_config();
    if (ctx->cfg.memory_m > kMaxM) ctx->cfg.memory_m = kMaxM;

    std::vector<int32_t> rp(static_cast<size_t>(num_vertices) + 1u, 0), nb, tmp;
    for (int32_t i = 0; i < num_vertices; ++i) {
        tmp.clear();
        for (int32_t e = row_ptr_host[i]; e < row_ptr_host[i + 1]; ++e) {
            const int32_t j = neighbors_host[e];
            if (j >= 0 && j < num_vertices && j != i) tmp.push_back(j);
        }
        std::sort(tmp.begin(), tmp.end());
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        nb.insert(nb.end(), tmp.begin(), tmp.end());
        rp[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(nb.size());
    }

    std::vector<float> ids(num_vertices), isd(num_vertices);
    std::vector<uint8_t> pin(num_vertices, 0);
    for (int32_t i = 0; i < num_vertices; ++i) {
        const int32_t d = rp[i + 1] - rp[i];
        ids[i] = 1.0f / static_cast<float>(d + 1);
        isd[i] = (d > 0) ? (1.0f / std::sqrt(static_cast<float>(d))) : 0.0f;
        if (pinned_mask_host) pin[i] = pinned_mask_host[i] ? 1 : 0;
    }

    const size_t n1 = static_cast<size_t>(num_vertices);
    const size_t n3 = 3u * n1;
    cudaMalloc(&ctx->d_row_ptr, (n1 + 1u) * sizeof(int32_t));
    cudaMalloc(&ctx->d_neighbors, std::max<size_t>(nb.size(), 1u) * sizeof(int32_t));
    cudaMalloc(&ctx->d_pin, n1 * sizeof(uint8_t));
    cudaMalloc(&ctx->d_inv_deg_self, n1 * sizeof(float));
    cudaMalloc(&ctx->d_inv_sqrt_off_deg, n1 * sizeof(float));

    cudaMemcpy(ctx->d_row_ptr, rp.data(), (n1 + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!nb.empty()) cudaMemcpy(ctx->d_neighbors, nb.data(), nb.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_pin, pin.data(), n1 * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_inv_deg_self, ids.data(), n1 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_inv_sqrt_off_deg, isd.data(), n1 * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&ctx->d_h, n1 * sizeof(float));
    cudaMalloc(&ctx->d_ish, n1 * sizeof(float));
    cudaMalloc(&ctx->d_den2, n1 * sizeof(float));
    cudaMalloc(&ctx->d_y2, n1 * sizeof(float));
    cudaMalloc(&ctx->d_s_buf, static_cast<size_t>(kMaxM) * n3 * sizeof(float));
    cudaMalloc(&ctx->d_y_buf, static_cast<size_t>(kMaxM) * n3 * sizeof(float));
    cudaMalloc(&ctx->d_g_mask, n3 * sizeof(float));
    cudaMalloc(&ctx->d_u_mask, n3 * sizeof(float));
    cudaMalloc(&ctx->d_y_cur, n3 * sizeof(float));
    cudaMalloc(&ctx->d_last_g, n3 * sizeof(float));
    cudaMalloc(&ctx->d_last_p, n3 * sizeof(float));
    cudaMalloc(&ctx->d_wq, n3 * sizeof(float));
    cudaMalloc(&ctx->d_qself, n3 * sizeof(float));
    cudaMalloc(&ctx->d_wyl, n3 * sizeof(float));
    cudaMalloc(&ctx->d_ylself, n3 * sizeof(float));
    cudaMalloc(&ctx->d_r0, n3 * sizeof(float));
    cudaMalloc(&ctx->d_st, kStSize * sizeof(float));
    cudaMalloc(&ctx->d_red, kRedSize * sizeof(float));
    ctx->num_blocks = (num_vertices + kBlock - 1) / kBlock;
    cudaMalloc(&ctx->d_partials, static_cast<size_t>(ctx->num_blocks) * kRedSize * sizeof(float));

    limba_cuda_reset_all(ctx, 0);
    cudaDeviceSynchronize();
    return ctx;
}

void limba_cuda_destroy(LimbaCudaContext* ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_row_ptr); cudaFree(ctx->d_neighbors); cudaFree(ctx->d_pin);
    cudaFree(ctx->d_inv_deg_self); cudaFree(ctx->d_inv_sqrt_off_deg);
    cudaFree(ctx->d_h); cudaFree(ctx->d_ish); cudaFree(ctx->d_den2); cudaFree(ctx->d_y2);
    cudaFree(ctx->d_s_buf); cudaFree(ctx->d_y_buf);
    cudaFree(ctx->d_g_mask); cudaFree(ctx->d_u_mask); cudaFree(ctx->d_y_cur);
    cudaFree(ctx->d_last_g); cudaFree(ctx->d_last_p);
    cudaFree(ctx->d_wq); cudaFree(ctx->d_qself); cudaFree(ctx->d_wyl); cudaFree(ctx->d_ylself);
    cudaFree(ctx->d_r0); cudaFree(ctx->d_st); cudaFree(ctx->d_red); cudaFree(ctx->d_partials);
    delete ctx;
}

void limba_cuda_reset_all(LimbaCudaContext* ctx, cudaStream_t stream) {
    if (!ctx) return;
    std::vector<float> ones(ctx->n, 1.0f);
    std::vector<float> st_init(kStSize, 0.0f);
    st_init[3] = 1.0f / (1.0f + ctx->cfg.neumann_w);
    cudaMemcpyAsync(ctx->d_h, ones.data(), ctx->n * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(ctx->d_last_g, 0, 3u * ctx->n * sizeof(float), stream);
    cudaMemsetAsync(ctx->d_last_p, 0, 3u * ctx->n * sizeof(float), stream);
    cudaMemcpyAsync(ctx->d_st, st_init.data(), kStSize * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(ctx->d_red, 0, kRedSize * sizeof(float), stream);
}

void limba_cuda_begin_step(LimbaCudaContext* ctx, cudaStream_t stream) {
    if (!ctx) return;
    k_begin_step<<<1, 64, 0, stream>>>(ctx->d_st, ctx->d_red);
}

void limba_cuda_iterate(
    LimbaCudaContext* ctx,
    const float*      d_grad_xyz,
    const float*      d_actual_prev_delta_xyz,
    float*            d_out_delta_xyz,
    cudaStream_t      stream
) {
    if (!ctx || !d_grad_xyz || !d_out_delta_xyz) return;
    const int grid = (ctx->n + kBlock - 1) / kBlock;
    const float* u_src = d_actual_prev_delta_xyz ? d_actual_prev_delta_xyz : ctx->d_last_p;

    k1_prep_curv_reduce<<<grid, kBlock, 0, stream>>>(
        d_grad_xyz, u_src, ctx->d_last_g, ctx->d_pin,
        ctx->d_row_ptr, ctx->d_neighbors, ctx->d_inv_deg_self,
        ctx->d_s_buf, ctx->d_y_buf,
        ctx->d_g_mask, ctx->d_u_mask, ctx->d_y_cur, ctx->d_den2, ctx->d_y2,
        ctx->d_st, ctx->d_partials, ctx->n, ctx->cfg.c_strain
    );
    k2_scalar_loop1<<<1, 1, 0, stream>>>(
        ctx->d_st, ctx->d_red, ctx->d_partials, grid, ctx->n,
        ctx->cfg.memory_m, ctx->cfg.lm_damp, ctx->cfg.cos_min, ctx->cfg.kink_thresh,
        ctx->cfg.max_step, ctx->cfg.initial_scale
    );
    k3_curv_and_whiten<<<grid, kBlock, 0, stream>>>(
        ctx->d_g_mask, ctx->d_u_mask, ctx->d_y_cur, ctx->d_den2, ctx->d_y2,
        ctx->d_pin, ctx->d_inv_sqrt_off_deg,
        ctx->d_h, ctx->d_s_buf, ctx->d_y_buf,
        ctx->d_wq, ctx->d_qself, ctx->d_wyl, ctx->d_ylself, ctx->d_ish,
        ctx->d_st, ctx->n, ctx->cfg.eta_up, ctx->cfg.eta_down, ctx->cfg.spike_snap
    );
    k4_neumann_reduce<<<grid, kBlock, 0, stream>>>(
        ctx->d_g_mask, ctx->d_wq, ctx->d_qself, ctx->d_wyl, ctx->d_ylself,
        ctx->d_ish, ctx->d_inv_sqrt_off_deg,
        ctx->d_row_ptr, ctx->d_neighbors, ctx->d_y_buf,
        ctx->d_r0, ctx->d_st, ctx->d_partials, ctx->n, ctx->cfg.neumann_w
    );
    k5_scalar_loop2<<<1, 1, 0, stream>>>(ctx->d_st, ctx->d_red, ctx->d_partials, grid, ctx->cfg.neumann_w);
    k6_finish<<<grid, kBlock, 0, stream>>>(
        ctx->d_g_mask, ctx->d_r0, ctx->d_ish, ctx->d_s_buf, ctx->d_pin,
        d_out_delta_xyz, ctx->d_last_g, ctx->d_last_p, ctx->d_st,
        ctx->n, ctx->cfg.neumann_w, ctx->cfg.max_step
    );
}

} // extern "C"
