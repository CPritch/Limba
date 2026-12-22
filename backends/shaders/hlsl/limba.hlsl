/*
 * Limba — HLSL Compute Shaders (DirectX 12 / Unity / Unreal / Vulkan HLSL)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Dual-annotated with DX12 register() slots and [[vk::binding()]] for direct
 * compilation via DXC (-T cs_6_0 or -spirv) or glslangValidator (-D).
 * Zero host sync and zero atomics (bit-deterministic parallel workgroup reductions).
 *
 * Buffer sizes:
 *   st_mem  : 128 + 79 * N floats (header 128 floats + 79 floats/vertex; init st_mem[3]=1/(1+w), h=1.0)
 *   red_buf : 48 + 48 * ceil(N / 128) floats (zero-filled at init)
 */

[[vk::binding(0, 0)]]
cbuffer LimbaParams : register(b0) {
    uint  num_vertices;
    uint  memory_m;
    float neumann_w;
    float c_strain;
    float eta_up;
    float eta_down;
    float spike_snap;
    float lm_damp;
    float cos_min;
    float kink_thresh;
    float max_step;
    float initial_scale;
};

[[vk::binding(1, 0)]] StructuredBuffer<float>    grad_in       : register(t0);
[[vk::binding(2, 0)]] StructuredBuffer<float>    prev_delta_in : register(t1);
[[vk::binding(3, 0)]] RWStructuredBuffer<float>  delta_out     : register(u0);
[[vk::binding(4, 0)]] StructuredBuffer<uint>     topo_data     : register(t2);
[[vk::binding(5, 0)]] StructuredBuffer<float4>   vert_meta     : register(t3);
[[vk::binding(6, 0)]] RWStructuredBuffer<float>  st_mem        : register(u1);
[[vk::binding(7, 0)]] RWStructuredBuffer<float>  red_buf       : register(u2);

static const uint MAX_M    = 8u;
static const uint RED_SIZE = 48u;
static const uint ST_HDR   = 128u;

groupshared float s_red[128];

float wgReduceSum(uint tid, float v) {
    s_red[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float res = s_red[0];
    GroupMemoryBarrierWithGroupSync();
    return res;
}

float wgReduceMax(uint tid, float v) {
    s_red[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] = max(s_red[tid], s_red[tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float res = s_red[0];
    GroupMemoryBarrierWithGroupSync();
    return res;
}

float ctaReduceSum(uint tid, uint slot, uint num_groups, bool is_active) {
    float sum = 0.0;
    float comp = 0.0;
    uint row_base = RED_SIZE + slot * num_groups;
    for (uint b_base = 0u; b_base < num_groups; b_base += 128u) {
        uint idx = b_base + tid;
        if (is_active && idx < num_groups) {
            float v = red_buf[row_base + idx] - comp;
            float t = sum + v;
            comp = (t - sum) - v;
            sum = t;
        }
    }
    return wgReduceSum(tid, sum);
}

float ctaReduceMax(uint tid, uint slot, uint num_groups, bool is_active) {
    float mx = 0.0;
    uint row_base = RED_SIZE + slot * num_groups;
    for (uint b_base = 0u; b_base < num_groups; b_base += 128u) {
        uint idx = b_base + tid;
        if (is_active && idx < num_groups) {
            mx = max(mx, red_buf[row_base + idx]);
        }
    }
    return wgReduceMax(tid, mx);
}

[numthreads(64, 1, 1)]
void limba_begin_step(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    if (tid == 0u) {
        st_mem[0] = 0.0;
        st_mem[2] = 0.0;
        st_mem[4] = 0.0;
    }
    if (tid < RED_SIZE) {
        red_buf[tid] = 0.0;
    }
}

[numthreads(128, 1, 1)]
void limba_k1_prep_curv_reduce(
    uint3 gid  : SV_DispatchThreadID,
    uint3 lid  : SV_GroupThreadID,
    uint3 wgid : SV_GroupID
) {
    uint i = gid.x;
    uint tid = lid.x;
    uint wg = wgid.x;
    uint n = num_vertices;
    uint num_groups = (n + 127u) / 128u;
    bool valid = (i < n);
    float4 meta = valid ? vert_meta[i] : float4(0.0, 0.0, 0.0, 0.0);
    bool free_v = valid && (meta.z > 0.5);

    uint off_den2  = ST_HDR + 2u * n;
    uint off_y2    = ST_HDR + 3u * n;
    uint off_gmask = ST_HDR + 4u * n;
    uint off_umask = ST_HDR + 7u * n;
    uint off_ycur  = ST_HDR + 10u * n;
    uint off_lastg = ST_HDR + 13u * n;
    uint off_sbuf  = ST_HDR + 31u * n;
    uint off_ybuf  = ST_HDR + 55u * n;

    float3 g = float3(0.0, 0.0, 0.0);
    if (free_v) {
        g = float3(grad_in[3u * i], grad_in[3u * i + 1u], grad_in[3u * i + 2u]);
    }
    if (valid) {
        st_mem[off_gmask + 3u * i]      = g.x;
        st_mem[off_gmask + 3u * i + 1u] = g.y;
        st_mem[off_gmask + 3u * i + 2u] = g.z;
    }

    float gn2 = dot(g, g);
    float b_gn2  = wgReduceSum(tid, gn2);
    float b_gmax = wgReduceMax(tid, gn2);
    if (tid == 0u) {
        red_buf[RED_SIZE + 0u * num_groups + wg] = b_gn2;
        red_buf[RED_SIZE + 1u * num_groups + wg] = b_gmax;
    }

    bool has_prev = (st_mem[0] > 0.5);
    float3 u = float3(0.0, 0.0, 0.0);
    float3 y = float3(0.0, 0.0, 0.0);
    float u2 = 0.0, y2 = 0.0, sy = 0.0, ug = 0.0, den2 = 0.0;

    if (has_prev) {
        if (free_v) {
            u = float3(prev_delta_in[3u * i], prev_delta_in[3u * i + 1u], prev_delta_in[3u * i + 2u]);
            float3 lg = float3(st_mem[off_lastg + 3u * i], st_mem[off_lastg + 3u * i + 1u], st_mem[off_lastg + 3u * i + 2u]);
            y = g - lg;
        }
        if (valid) {
            st_mem[off_umask + 3u * i]      = u.x;
            st_mem[off_umask + 3u * i + 1u] = u.y;
            st_mem[off_umask + 3u * i + 2u] = u.z;
            st_mem[off_ycur  + 3u * i]      = y.x;
            st_mem[off_ycur  + 3u * i + 1u] = y.y;
            st_mem[off_ycur  + 3u * i + 2u] = y.z;
        }

        u2 = dot(u, u);
        y2 = dot(y, y);
        sy = dot(u, y);
        ug = dot(u, g);
        den2 = u2;

        if (free_v && c_strain > 0.0) {
            float3 s_sum = u;
            float su2 = u2;
            uint beg = topo_data[i];
            uint end = topo_data[i + 1u];
            uint nb_base = n + 1u;
            for (uint e = beg; e < end; ++e) {
                uint j = topo_data[nb_base + e];
                if (vert_meta[j].z > 0.5) {
                    float3 nu = float3(prev_delta_in[3u * j], prev_delta_in[3u * j + 1u], prev_delta_in[3u * j + 2u]);
                    s_sum += nu;
                    su2 += dot(nu, nu);
                }
            }
            float id = meta.x;
            float strain2 = max(u2 - 2.0 * dot(u, s_sum) * id + su2 * id, 0.0);
            den2 = u2 + c_strain * strain2;
        }
        if (valid) {
            st_mem[off_den2 + i] = den2;
            st_mem[off_y2   + i] = y2;
        }
    }

    float r_u2   = wgReduceSum(tid, u2);
    float r_y2   = wgReduceSum(tid, y2);
    float r_sy   = wgReduceSum(tid, sy);
    float r_ug   = wgReduceSum(tid, ug);
    float r_den2 = wgReduceSum(tid, den2);
    if (tid == 0u && has_prev) {
        red_buf[RED_SIZE + 2u  * num_groups + wg] = r_u2;
        red_buf[RED_SIZE + 3u  * num_groups + wg] = r_y2;
        red_buf[RED_SIZE + 4u  * num_groups + wg] = r_sy;
        red_buf[RED_SIZE + 5u  * num_groups + wg] = r_den2;
        red_buf[RED_SIZE + 6u  * num_groups + wg] = r_y2;
        red_buf[RED_SIZE + 42u * num_groups + wg] = r_ug;
    }

    uint hist_len = has_prev ? (uint)st_mem[2] : 0u;
    uint stride = 3u * n;
    for (uint k = 0u; k < MAX_M; ++k) {
        bool active_k = (k < hist_len);
        uint sl = active_k ? (uint)st_mem[16u + k] : 0u;
        float d_sg = 0.0, d_sy = 0.0, d_uy = 0.0;
        if (active_k && valid) {
            uint so = off_sbuf + sl * stride + 3u * i;
            uint yo = off_ybuf + sl * stride + 3u * i;
            float3 sk = float3(st_mem[so], st_mem[so + 1u], st_mem[so + 2u]);
            float3 yk = float3(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
            d_sg = dot(sk, g);
            d_sy = dot(sk, y);
            d_uy = dot(u, yk);
        }
        float b_sg = wgReduceSum(tid, d_sg);
        float b_sy = wgReduceSum(tid, d_sy);
        float b_uy = wgReduceSum(tid, d_uy);
        if (tid == 0u && active_k) {
            red_buf[RED_SIZE + (10u + sl) * num_groups + wg] = b_sg;
            red_buf[RED_SIZE + (18u + sl) * num_groups + wg] = b_sy;
            red_buf[RED_SIZE + (26u + sl) * num_groups + wg] = b_uy;
        }
    }
}

[numthreads(128, 1, 1)]
void limba_k2_scalar_loop1(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint num_groups = (num_vertices + 127u) / 128u;
    float step_iter = st_mem[0];
    bool has_prev = (step_iter > 0.5);
    uint hist_len_u = has_prev ? (uint)st_mem[2] : 0u;

    float r0 = ctaReduceSum(tid, 0u, num_groups, true);
    float r1 = ctaReduceMax(tid, 1u, num_groups, true);
    if (tid == 0u) {
        red_buf[0] = r0;
        red_buf[1] = r1;
    }

    float r2  = ctaReduceSum(tid, 2u,  num_groups, has_prev);
    float r3  = ctaReduceSum(tid, 3u,  num_groups, has_prev);
    float r4  = ctaReduceSum(tid, 4u,  num_groups, has_prev);
    float r5  = ctaReduceSum(tid, 5u,  num_groups, has_prev);
    float r6  = ctaReduceSum(tid, 6u,  num_groups, has_prev);
    float r42 = ctaReduceSum(tid, 42u, num_groups, has_prev);
    if (tid == 0u && has_prev) {
        red_buf[2]  = r2;
        red_buf[3]  = r3;
        red_buf[4]  = r4;
        red_buf[5]  = r5;
        red_buf[6]  = r6;
        red_buf[42] = r42;
    }

    for (uint k = 0u; k < MAX_M; ++k) {
        bool active_k = has_prev && (k < hist_len_u);
        uint sl = active_k ? (uint)st_mem[16u + k] : 0u;
        float rsg = ctaReduceSum(tid, 10u + sl, num_groups, active_k);
        float rsy = ctaReduceSum(tid, 18u + sl, num_groups, active_k);
        float ruy = ctaReduceSum(tid, 26u + sl, num_groups, active_k);
        if (tid == 0u && active_k) {
            red_buf[10u + sl] = rsg;
            red_buf[18u + sl] = rsy;
            red_buf[26u + sl] = ruy;
        }
    }

    if (tid != 0u) return;

    float has_h       = st_mem[1];
    int   hist_len    = (int)st_mem[2];
    float g_prev_norm = st_mem[4];
    int   mem_m       = (int)clamp(memory_m, 1u, MAX_M);

    float g_norm = sqrt(max(red_buf[0], 0.0));
    float g_vmax = sqrt(max(red_buf[1], 0.0));
    st_mem[15] = g_norm;

    if (g_norm < 1e-20) {
        st_mem[8]  = 2.0;
        st_mem[5]  = -1.0;
        st_mem[13] = 0.0;
        st_mem[0]  = step_iter + 1.0;
        st_mem[4]  = 0.0;
        return;
    }

    if (step_iter < 0.5 && has_h < 0.5) {
        float sc = -initial_scale / (g_vmax + 1e-12);
        if (max_step > 0.0 && abs(sc) * g_vmax > max_step) {
            sc = -max_step / (g_vmax + 1e-12);
        }
        st_mem[8]  = 1.0;
        st_mem[9]  = sc;
        st_mem[5]  = -1.0;
        st_mem[13] = 0.0;
        st_mem[0]  = step_iter + 1.0;
        st_mem[4]  = g_norm;
        return;
    }

    st_mem[8] = 0.0;
    int   write_slot  = -1;
    float kink        = 0.0;
    float update_curv = 0.0;
    for (uint sl = 0u; sl < MAX_M; ++sl) st_mem[40u + sl] = 0.0;

    if (has_prev) {
        float u_norm   = sqrt(max(red_buf[2], 0.0));
        float y_norm   = sqrt(max(red_buf[3], 0.0));
        float sy       = red_buf[4];
        float sum_den2 = red_buf[5];
        float sum_y2   = red_buf[6];

        if (u_norm > 1e-20) {
            update_curv = 1.0;
            float mean_den2 = sum_den2 / max((float)num_vertices, 1.0);
            st_mem[6] = 1e-14 * max(mean_den2, 1e-22);
            st_mem[7] = clamp(sqrt(sum_y2 / max(sum_den2, 1e-30)), 1e-4, 1e10);
        }

        if (g_prev_norm > 0.0 && g_norm > kink_thresh * g_prev_norm) {
            kink = 1.0;
            hist_len = 0;
        } else {
            float un_yn = u_norm * y_norm;
            if (sy > cos_min * un_yn && un_yn > 1e-24 && mem_m > 0) {
                int new_slot = 0;
                if (hist_len < mem_m) {
                    new_slot = hist_len;
                    st_mem[16 + hist_len] = (float)new_slot;
                    ++hist_len;
                } else {
                    new_slot = (int)st_mem[16];
                    for (int k = 0; k < mem_m - 1; ++k) st_mem[16 + k] = st_mem[16 + k + 1];
                    st_mem[16 + mem_m - 1] = (float)new_slot;
                }
                write_slot = new_slot;
                uint ns = (uint)new_slot;
                st_mem[24u + ns] = 1.0 / (sy + lm_damp * un_yn + 1e-12);
                st_mem[32u + ns] = sy;
                red_buf[10u + ns] = red_buf[42];

                st_mem[64u + ns * MAX_M + ns] = sy;
                for (int k = 0; k < hist_len - 1; ++k) {
                    uint os = (uint)st_mem[16 + k];
                    st_mem[64u + os * MAX_M + ns] = red_buf[18u + os];
                    st_mem[64u + ns * MAX_M + os] = red_buf[26u + os];
                }
            } else {
                hist_len = 0;
            }
        }
    }

    st_mem[2]  = (float)hist_len;
    st_mem[5]  = (float)write_slot;
    st_mem[13] = update_curv;
    st_mem[14] = kink;
    st_mem[11] = (hist_len > 0) ? st_mem[16 + hist_len - 1] : -1.0;

    for (int i = hist_len - 1; i >= 0; --i) {
        uint si = (uint)st_mem[16 + i];
        float sq = red_buf[10u + si];
        for (int j = i + 1; j < hist_len; ++j) {
            uint sj = (uint)st_mem[16 + j];
            sq -= st_mem[40u + sj] * st_mem[64u + si * MAX_M + sj];
        }
        st_mem[40u + si] = st_mem[24u + si] * sq;
    }

    red_buf[7] = 0.0;
    red_buf[8] = 0.0;
    red_buf[9] = 0.0;
    for (uint sl = 0u; sl < MAX_M; ++sl) red_buf[34u + sl] = 0.0;
}

[numthreads(128, 1, 1)]
void limba_k3_curv_whiten(uint3 gid : SV_DispatchThreadID) {
    if (st_mem[8] > 0.5) return;
    uint i = gid.x;
    uint n = num_vertices;
    if (i >= n) return;

    float4 meta = vert_meta[i];
    bool free_v = (meta.z > 0.5);

    uint off_h      = ST_HDR;
    uint off_ish    = ST_HDR + n;
    uint off_den2   = ST_HDR + 2u * n;
    uint off_y2     = ST_HDR + 3u * n;
    uint off_gmask  = ST_HDR + 4u * n;
    uint off_umask  = ST_HDR + 7u * n;
    uint off_ycur   = ST_HDR + 10u * n;
    uint off_wq     = ST_HDR + 16u * n;
    uint off_qself  = ST_HDR + 19u * n;
    uint off_wyl    = ST_HDR + 22u * n;
    uint off_ylself = ST_HDR + 25u * n;
    uint off_sbuf   = ST_HDR + 31u * n;
    uint off_ybuf   = ST_HDR + 55u * n;

    float hi = st_mem[off_h + i];
    if (st_mem[13] > 0.5) {
        float d2  = st_mem[off_den2 + i];
        float yv2 = st_mem[off_y2   + i];
        bool  ok  = (d2 > st_mem[6]) && (yv2 > 1e-28);
        float h_obs = clamp(sqrt(yv2 / max(d2, 1e-30)), 1e-4, 1e10);
        if (st_mem[1] < 0.5) {
            hi = ok ? h_obs : st_mem[7];
        } else if (ok) {
            float eta = (h_obs > hi) ? eta_up : eta_down;
            float h_new = exp((1.0 - eta) * log(max(hi, 1e-10)) + eta * log(max(h_obs, 1e-10)));
            if (spike_snap > 0.0 && h_obs > spike_snap * h_new) h_new = h_obs;
            hi = h_new;
        }
        st_mem[off_h + i] = hi;
    }

    float ish = free_v ? rsqrt(max(hi, 1e-8)) : 0.0;
    st_mem[off_ish + i] = ish;

    uint stride = 3u * n;
    int write_slot = (int)st_mem[5];
    if (write_slot >= 0) {
        uint so = off_sbuf + (uint)write_slot * stride + 3u * i;
        uint yo = off_ybuf + (uint)write_slot * stride + 3u * i;
        st_mem[so]      = st_mem[off_umask + 3u * i];
        st_mem[so + 1u] = st_mem[off_umask + 3u * i + 1u];
        st_mem[so + 2u] = st_mem[off_umask + 3u * i + 2u];
        st_mem[yo]      = st_mem[off_ycur  + 3u * i];
        st_mem[yo + 1u] = st_mem[off_ycur  + 3u * i + 1u];
        st_mem[yo + 2u] = st_mem[off_ycur  + 3u * i + 2u];
    }

    float3 q = float3(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
    int hist_len = (int)st_mem[2];
    for (int k = 0; k < hist_len; ++k) {
        uint sl = (uint)st_mem[16 + k];
        float ak = st_mem[40u + sl];
        uint yo = off_ybuf + sl * stride + 3u * i;
        q -= ak * float3(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
    }

    float isd = meta.y;
    float3 qs = q * ish;
    float3 wq = qs * isd;
    st_mem[off_qself + 3u * i]      = qs.x;
    st_mem[off_qself + 3u * i + 1u] = qs.y;
    st_mem[off_qself + 3u * i + 2u] = qs.z;
    st_mem[off_wq    + 3u * i]      = wq.x;
    st_mem[off_wq    + 3u * i + 1u] = wq.y;
    st_mem[off_wq    + 3u * i + 2u] = wq.z;

    int last_sl = (int)st_mem[11];
    if (last_sl >= 0) {
        uint yo = off_ybuf + (uint)last_sl * stride + 3u * i;
        float3 yl  = float3(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
        float3 yls = yl * ish;
        float3 wyl = yls * isd;
        st_mem[off_ylself + 3u * i]      = yls.x;
        st_mem[off_ylself + 3u * i + 1u] = yls.y;
        st_mem[off_ylself + 3u * i + 2u] = yls.z;
        st_mem[off_wyl    + 3u * i]      = wyl.x;
        st_mem[off_wyl    + 3u * i + 1u] = wyl.y;
        st_mem[off_wyl    + 3u * i + 2u] = wyl.z;
    }
}

[numthreads(128, 1, 1)]
void limba_k4_neumann_reduce(
    uint3 gid  : SV_DispatchThreadID,
    uint3 lid  : SV_GroupThreadID,
    uint3 wgid : SV_GroupID
) {
    bool active_step = (st_mem[8] <= 0.5);
    uint i = gid.x;
    uint tid = lid.x;
    uint wg = wgid.x;
    uint n = num_vertices;
    uint num_groups = (n + 127u) / 128u;
    bool valid = active_step && (i < n);

    uint off_ish    = ST_HDR + n;
    uint off_gmask  = ST_HDR + 4u * n;
    uint off_wq     = ST_HDR + 16u * n;
    uint off_qself  = ST_HDR + 19u * n;
    uint off_wyl    = ST_HDR + 22u * n;
    uint off_ylself = ST_HDR + 25u * n;
    uint off_r0     = ST_HDR + 28u * n;
    uint off_ybuf   = ST_HDR + 55u * n;

    uint hist_len = active_step ? (uint)st_mem[2] : 0u;
    int  last_sl  = active_step ? (int)st_mem[11] : -1;

    float3 r0 = float3(0.0, 0.0, 0.0);
    float3 hy = float3(0.0, 0.0, 0.0);

    if (valid) {
        float3 s0 = float3(0.0, 0.0, 0.0);
        float3 sy = float3(0.0, 0.0, 0.0);
        if (neumann_w > 0.0) {
            uint beg = topo_data[i];
            uint end = topo_data[i + 1u];
            uint nb_base = n + 1u;
            for (uint e = beg; e < end; ++e) {
                uint j = topo_data[nb_base + e];
                s0 += float3(st_mem[off_wq + 3u * j], st_mem[off_wq + 3u * j + 1u], st_mem[off_wq + 3u * j + 2u]);
                if (last_sl >= 0) {
                    sy += float3(st_mem[off_wyl + 3u * j], st_mem[off_wyl + 3u * j + 1u], st_mem[off_wyl + 3u * j + 2u]);
                }
            }
        }
        float ish   = st_mem[off_ish + i];
        float w_isd = neumann_w * vert_meta[i].y;
        float3 qs = float3(st_mem[off_qself + 3u * i], st_mem[off_qself + 3u * i + 1u], st_mem[off_qself + 3u * i + 2u]);
        r0 = (qs + w_isd * s0) * ish;
        st_mem[off_r0 + 3u * i]      = r0.x;
        st_mem[off_r0 + 3u * i + 1u] = r0.y;
        st_mem[off_r0 + 3u * i + 2u] = r0.z;
        if (last_sl >= 0) {
            float3 yls = float3(st_mem[off_ylself + 3u * i], st_mem[off_ylself + 3u * i + 1u], st_mem[off_ylself + 3u * i + 2u]);
            hy = (yls + w_isd * sy) * ish;
        }
    }

    float gr = 0.0;
    if (valid) {
        float3 g = float3(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
        gr = dot(g, r0);
    }
    float b_gr = wgReduceSum(tid, gr);
    if (tid == 0u && active_step) {
        red_buf[RED_SIZE + 7u * num_groups + wg] = b_gr;
    }

    uint stride = 3u * n;
    float yhy = 0.0;
    if (valid && last_sl >= 0) {
        uint yo = off_ybuf + (uint)last_sl * stride + 3u * i;
        float3 yl = float3(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
        yhy = dot(yl, hy);
    }
    float b_yhy = wgReduceSum(tid, yhy);
    if (tid == 0u && active_step && last_sl >= 0) {
        red_buf[RED_SIZE + 8u * num_groups + wg] = b_yhy;
    }

    for (uint k = 0u; k < MAX_M; ++k) {
        bool active_k = (k < hist_len);
        uint sl = active_k ? (uint)st_mem[16u + k] : 0u;
        float yr = 0.0;
        if (active_k && valid) {
            uint yo = off_ybuf + sl * stride + 3u * i;
            float3 yk = float3(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
            yr = dot(yk, r0);
        }
        float b_yr = wgReduceSum(tid, yr);
        if (tid == 0u && active_k) {
            red_buf[RED_SIZE + (34u + sl) * num_groups + wg] = b_yr;
        }
    }
}

[numthreads(128, 1, 1)]
void limba_k5_scalar_loop2(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint num_groups = (num_vertices + 127u) / 128u;
    bool active_step = (st_mem[8] <= 0.5);
    uint hist_len_u = active_step ? (uint)st_mem[2] : 0u;
    int  last_sl_r  = active_step ? (int)st_mem[11] : -1;

    float r7 = ctaReduceSum(tid, 7u, num_groups, active_step);
    float r8 = ctaReduceSum(tid, 8u, num_groups, active_step && (last_sl_r >= 0));
    if (tid == 0u && active_step) {
        red_buf[7] = r7;
        if (last_sl_r >= 0) red_buf[8] = r8;
    }

    for (uint k = 0u; k < MAX_M; ++k) {
        bool active_k = active_step && (k < hist_len_u);
        uint sl = active_k ? (uint)st_mem[16u + k] : 0u;
        float ryr = ctaReduceSum(tid, 34u + sl, num_groups, active_k);
        if (tid == 0u && active_k) {
            red_buf[34u + sl] = ryr;
        }
    }

    if (tid != 0u) return;

    if (!active_step) {
        for (uint i = 0u; i < RED_SIZE; ++i) red_buf[i] = 0.0;
        return;
    }
    if (st_mem[13] > 0.5) st_mem[1] = 1.0;

    int hist_len = (int)st_mem[2];
    float gain   = st_mem[3];
    float def_g  = 1.0 / (1.0 + neumann_w);
    float gamma  = def_g;

    if (hist_len > 0) {
        uint last_sl = (uint)st_mem[11];
        gamma = clamp(st_mem[32u + last_sl] / max(red_buf[8], 1e-20), 0.15, 2.5);
        gain  = 0.7 * gain + 0.3 * gamma;
        st_mem[3] = gain;
    } else {
        gamma = (st_mem[14] > 0.5) ? (0.5 * def_g) : min(gain, 1.3 * def_g);
    }
    st_mem[10] = gamma;

    for (uint sl = 0u; sl < MAX_M; ++sl) st_mem[48u + sl] = 0.0;
    for (int i = 0; i < hist_len; ++i) {
        uint si = (uint)st_mem[16 + i];
        float yr = gamma * red_buf[34u + si];
        for (int j = 0; j < i; ++j) {
            uint sj = (uint)st_mem[16 + j];
            yr += st_mem[48u + sj] * st_mem[64u + sj * MAX_M + si];
        }
        st_mem[48u + si] = st_mem[40u + si] - st_mem[24u + si] * yr;
    }

    float g_dot_r = gamma * red_buf[7];
    for (int k = 0; k < hist_len; ++k) {
        uint sk = (uint)st_mem[16 + k];
        g_dot_r += st_mem[48u + sk] * red_buf[10u + sk];
    }
    if (g_dot_r <= 0.0) {
        st_mem[12] = 1.0;
        st_mem[2]  = 0.0;
    } else {
        st_mem[12] = 0.0;
    }

    st_mem[0] += 1.0;
    st_mem[4]  = st_mem[15];
    for (uint i = 0u; i < RED_SIZE; ++i) red_buf[i] = 0.0;
}

[numthreads(128, 1, 1)]
void limba_k6_finish(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    uint n = num_vertices;
    if (i >= n) return;

    bool free_v = (vert_meta[i].z > 0.5);
    uint off_ish   = ST_HDR + n;
    uint off_gmask = ST_HDR + 4u * n;
    uint off_lastg = ST_HDR + 13u * n;
    uint off_r0    = ST_HDR + 28u * n;
    uint off_sbuf  = ST_HDR + 31u * n;

    float3 g = float3(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
    float3 u = float3(0.0, 0.0, 0.0);

    if (st_mem[8] > 1.5) {
        u = float3(0.0, 0.0, 0.0);
    } else if (st_mem[8] > 0.5) {
        u = st_mem[9] * g;
    } else if (st_mem[12] > 0.5) {
        float ish = st_mem[off_ish + i];
        u = ((-0.7 / (1.0 + neumann_w)) * ish * ish) * g;
    } else {
        float ng = -st_mem[10];
        u = ng * float3(st_mem[off_r0 + 3u * i], st_mem[off_r0 + 3u * i + 1u], st_mem[off_r0 + 3u * i + 2u]);
        int hist_len = (int)st_mem[2];
        uint stride = 3u * n;
        for (int k = 0; k < hist_len; ++k) {
            uint sl = (uint)st_mem[16 + k];
            float nc = -st_mem[48u + sl];
            uint so = off_sbuf + sl * stride + 3u * i;
            u += nc * float3(st_mem[so], st_mem[so + 1u], st_mem[so + 2u]);
        }
    }

    if (max_step > 0.0) {
        float un = length(u);
        if (un > max_step) {
            u *= (max_step / un);
        }
    }
    if (!free_v) u = float3(0.0, 0.0, 0.0);

    delta_out[3u * i]               = u.x;
    delta_out[3u * i + 1u]          = u.y;
    delta_out[3u * i + 2u]          = u.z;
    st_mem[off_lastg + 3u * i]      = g.x;
    st_mem[off_lastg + 3u * i + 1u] = g.y;
    st_mem[off_lastg + 3u * i + 2u] = g.z;
}
